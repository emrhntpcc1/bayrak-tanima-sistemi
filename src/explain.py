"""
Adım 6 - Açıklanabilirlik: Grad-CAM
===================================
Grad-CAM (Selvaraju ve ark., 2017), bir CNN'in belirli bir sınıf kararını verirken
görüntünün hangi bölgelerine dayandığını ısı haritası olarak gösterir.

Nasıl çalışır:
  1) Görüntü modelden geçirilir; son evrişim katmanının çıktısı (ör. MobileNetV3'te
     960 kanal x 7x7) saklanır. Bu katman hem anlamlı (yüksek seviye) hem de hâlâ
     konum bilgisi taşıyan son katmandır.
  2) Seçilen sınıfın skoru bu katmana göre türevlenir (geri yayılım).
  3) Her kanalın türevlerinin ortalaması o kanalın "önemi" kabul edilir.
  4) Kanallar önemleriyle ağırlıklandırılıp toplanır, negatifler atılır (ReLU).
     7x7 harita görüntü boyutuna büyütülüp üzerine bindirilir.
Kırmızı bölgeler: o sınıfın skorunu en çok artıran bölgeler.

Üretilen dosyalar (results/<model>/):
  gradcam_correct.png   Doğru tahminlerden örnekler (her ülkeden farklı, rastgele)
  gradcam_wrong.png     Tüm hatalı tahminler: görsel | tahmin edilen sınıf haritası |
                        gerçek sınıf haritası

Test kümesindeki tahminler evaluate.py'nin yazdığı predictions.csv'den okunur;
burada yeni bir değerlendirme yapılmaz.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\explain.py --model mobilenet_v3
"""

import argparse
import csv
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import DATA_DIR, eval_transform
from evaluate import load_trained_model
from models import MODELS, PROJECT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mobilenet_v3", choices=list(MODELS))
    p.add_argument("--n-correct", type=int, default=12, help="çizilecek doğru örnek sayısı")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class GradCAM:
    """model.features'ın (üç modelde de son evrişim bloğu) çıktısı üzerinden Grad-CAM."""

    def __init__(self, model):
        self.model = model
        self.activations = None
        # DenseNet'te model.features BatchNorm ile biter; son ReLU forward() içinde ayrıca
        # uygulanır. Grad-CAM'in pozitif aktivasyonlarla çalışması için ReLU'yu burada
        # uygulayıp kopyasını döndürüyoruz (ReLU iki kez uygulansa da sonuç aynı kalır;
        # kopya, forward()'daki yerinde (inplace) ReLU'nun sakladığımız tensörü bozmaması için).
        self.apply_relu = type(model).__name__ == "DenseNet"
        model.features.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        if self.apply_relu:
            out = F.relu(out)
        out.retain_grad()          # geri yayılımda bu tensörün türevini sakla
        self.activations = out
        return out.clone() if self.apply_relu else out

    def __call__(self, x, class_indices):
        """x: (1, 3, H, W). class_indices: haritası istenen sınıflar. (haritalar, olasılıklar) döndürür."""
        logits = self.model(x)
        probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
        maps = []
        for c in class_indices:
            self.model.zero_grad()
            self.activations.grad = None
            logits[0, c].backward(retain_graph=True)
            A = self.activations[0]                      # (K, h, w)
            grad = self.activations.grad[0]              # gradyan asıl tensörde tutulur
            weights = grad.mean(dim=(1, 2))              # her kanalın önemi
            cam = F.relu((weights[:, None, None] * A).sum(0))
            cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear",
                                align_corners=False)[0, 0]
            cam = cam / (cam.max() + 1e-8)
            maps.append(cam.detach().cpu().numpy())
        return maps, probs


def overlay(ax, img, cam, title, color="black"):
    ax.imshow(img)
    ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=8, color=color)
    ax.axis("off")


def show(ax, img, title, color="black"):
    ax.imshow(img)
    ax.set_title(title, fontsize=8, color=color)
    ax.axis("off")


def main():
    args = parse_args()
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_trained_model(args.model, device)
    names = ckpt["class_names"]
    size = ckpt["img_size"]
    idx = {n: i for i, n in enumerate(names)}
    cam = GradCAM(model)
    out_dir = PROJECT / "results" / args.model

    with open(out_dir / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    wrong = [r for r in rows if r["correct"] == "False"]
    correct = [r for r in rows if r["correct"] == "True"]
    # Her ülkeden en fazla bir doğru örnek
    by_country = {}
    for r in random.sample(correct, len(correct)):
        by_country.setdefault(r["true"], r)
    correct_pick = random.sample(list(by_country.values()), min(args.n_correct, len(by_country)))

    def load(r):
        path = DATA_DIR / r["image"].replace("\\", "/")
        pil = Image.open(path).convert("RGB")
        x = eval_transform(pil)[None].to(device)
        return np.asarray(pil.resize((size, size), Image.BILINEAR)), x

    # ------------------------------------------------ Doğru tahminler
    cols = 6
    nrows = (len(correct_pick) + cols - 1) // cols
    fig, axes = plt.subplots(nrows * 2, cols, figsize=(cols * 2.4, nrows * 5))
    for k, r in enumerate(correct_pick):
        img, x = load(r)
        (m,), probs = cam(x, [idx[r["pred"]]])
        row, col = (k // cols) * 2, k % cols
        show(axes[row, col], img, r["true"])
        overlay(axes[row + 1, col], img, m, f"Grad-CAM: {r['pred']} (%{probs[idx[r['pred']]] * 100:.0f})",
                color="green")
    fig.suptitle(f"{args.model} - Grad-CAM, doğru tahminler (test kümesi)\n"
                 "Kırmızı bölgeler tahmin edilen sınıfın skorunu en çok artıran bölgelerdir", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "gradcam_correct.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------ Hatalı tahminler
    fig, axes = plt.subplots(len(wrong), 3, figsize=(8, 2.7 * len(wrong)), squeeze=False)
    for k, r in enumerate(wrong):
        img, x = load(r)
        (m_pred, m_true), probs = cam(x, [idx[r["pred"]], idx[r["true"]]])
        show(axes[k, 0], img, f"Gerçek: {r['true']}\n{r['image'].split(chr(92))[-1]}")
        overlay(axes[k, 1], img, m_pred,
                f"Tahmin: {r['pred']} (%{probs[idx[r['pred']]] * 100:.0f})", color="red")
        overlay(axes[k, 2], img, m_true,
                f"Gerçek sınıf: {r['true']} (%{probs[idx[r['true']]] * 100:.0f})", color="green")
    fig.suptitle(f"{args.model} - Grad-CAM, hatalı tahminlerin tamamı ({len(wrong)} görsel)\n"
                 "Orta: modelin seçtiği sınıfın haritası | Sağ: doğru sınıfın haritası", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / fig.get_figheight()))   # başlığa yer bırak
    fig.savefig(out_dir / "gradcam_wrong.png", dpi=130)
    plt.close(fig)

    print(f"Kaydedildi: {out_dir / 'gradcam_correct.png'}")
    print(f"Kaydedildi: {out_dir / 'gradcam_wrong.png'}")


if __name__ == "__main__":
    main()
