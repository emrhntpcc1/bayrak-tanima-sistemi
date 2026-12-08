"""
ONNX tahminci
=============
Uygulamanın (ve sunucunun) kullandığı tahmin kodu.
PyTorch'a ihtiyaç duymaz; yalnızca onnxruntime, numpy ve Pillow kullanır.
Böylece sunucu daha hafif olur ve daha hızlı açılır.

Ön işleme ayarları (boyut, ortalama, std) model_info.json dosyasından okunur.
Bu dosyayı export.py, eğitimde kullanılan ayarlardan üretir. Böylece
uygulamadaki ön işleme eğitimdekiyle birebir aynı olur.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


# Renk doğrulaması: bazı ülkelerin bayrağında mutlaka bulunan bir renk vardır.
# Model o ülkeyi söylediği halde görüntüde bu renk neredeyse hiç yoksa,
# bu aslında listede olmayan bir bayraktır ve "bayrak bulamadım" denir.
#
# Neden yalnızca Kolombiya: test kümesindeki 691 bayrak ters çevrilerek denendi
# (180°, ayna, dikey). %50'nin üzerinde güvenle yanlış cevap veren tek gerçek durum
# ters Ukrayna -> Kolombiya oldu (4/9, %51-72 güven): sarı üstte, mavi altta kalınca
# Kolombiya'nın üst yarısına benziyor ama Kolombiya'nın kırmızı şeridi yok.
# (Polonya <-> Endonezya da karışıyor ama ters Polonya gerçekten Endonezya bayrağıdır.)
#
# Ölçüm: Kolombiya'nın 49 görüntüsünün (train/val/test) hepsinde kırmızı oranı
# en az %2,4; ters Ukrayna'ların 3/4'ünde %0. Sınır %2.
REQUIRED_RED_RATIO = {"Colombia": 0.02}


def red_ratio(rgb):
    """224x224 RGB (uint8 dizisi) görüntüde kırmızı sayılan piksellerin oranı."""
    rgb = rgb.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    red = (r > 1.3 * b) & (r > 1.3 * g) & (r > 90)
    return float(red.mean())


class FlagPredictor:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        with open(model_dir / "model_info.json", encoding="utf-8") as f:
            self.info = json.load(f)
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.class_names = self.info["class_names"]
        self.size = self.info["img_size"]
        self.mean = np.array(self.info["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(self.info["std"], dtype=np.float32).reshape(3, 1, 1)

    def resized_rgb(self, image):
        """Modelin gördüğü görüntü: EXIF yönü düzeltilmiş, 224x224, RGB (uint8)."""
        # Telefon fotoğrafları yönü (dikey/yatay) EXIF bilgisinde saklar; düzeltiyoruz
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")  # PNG'lerdeki saydamlık (RGBA) veya gri görseller için
        image = image.resize((self.size, self.size), Image.BILINEAR)
        return np.asarray(image)

    def color_mismatch(self, image, country):
        """Ülkenin bayrağında olması gereken renk görüntüde yoksa True (bkz. REQUIRED_RED_RATIO)."""
        min_red = REQUIRED_RED_RATIO.get(country)
        return min_red is not None and red_ratio(self.resized_rgb(image)) < min_red

    def preprocess(self, image):
        """
        Eğitimdeki eval_transform'un numpy karşılığı:
          Resize(224x224) -> ToTensor (0-1 aralığı, C,H,W) -> Normalize(mean, std)
        """
        x = np.asarray(self.resized_rgb(image), dtype=np.float32) / 255.0   # (H, W, C), 0-1
        x = x.transpose(2, 0, 1)                           # (C, H, W)
        x = (x - self.mean) / self.std
        return x[np.newaxis]                               # (1, C, H, W): tek görsellik grup

    def predict(self, image, top_k=5):
        """En olası top_k ülkeyi [(ülke, olasılık), ...] olarak döndürür."""
        logits = self.session.run(None, {self.input_name: self.preprocess(image)})[0][0]
        # Softmax: skorları toplamı 1 olan olasılıklara çevirir
        # (en büyük değeri çıkarmak sayısal taşmayı önler, sonucu değiştirmez)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        top = np.argsort(-probs)[:top_k]
        return [(self.class_names[i], float(probs[i])) for i in top]
