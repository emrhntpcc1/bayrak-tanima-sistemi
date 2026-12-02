"""
Veri yükleme, ön işleme ve veri artırma
=======================================
Eğitim, değerlendirme ve uygulama aynı ön işleme ayarlarını buradan alır.
Böylece modelin eğitimde gördüğü görüntü ile uygulamada gördüğü görüntü
birebir aynı şekilde hazırlanmış olur.
"""

from pathlib import Path

from torchvision import datasets, transforms

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "data" / "processed"

IMG_SIZE = 224  # Modeller ImageNet'te 224x224 görsellerle eğitildi

# ImageNet'in kanal (R, G, B) ortalaması ve standart sapması.
# Önceden eğitilmiş ağırlıklar bu ölçekte normalize edilmiş girdi bekler:
#   piksel = (piksel/255 - ortalama) / std
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# Değerlendirme ve uygulama: yalnızca boyutlandırma + normalizasyon.
# Burada rastgelelik yok; aynı görsel her zaman aynı girdiyi üretir.
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),                 # 0-255 -> 0-1 ve (H,W,C) -> (C,H,W)
    transforms.Normalize(MEAN, STD),
])

# Eğitim: veri artırma. Her epoch'ta aynı görselin farklı bir versiyonunu
# üreterek modelin ezberlemesini zorlaştırır ve kamerayla çekilmiş
# fotoğraflardaki koşulları (açı, ışık, bulanıklık) taklit eder.
#
# BİLEREK KULLANMADIKLARIMIZ:
#   - Yatay çevirme (RandomHorizontalFlip): bayrağın yönünü bozar.
#     Örneğin İrlanda bayrağı çevrilince Fildişi Sahili bayrağına dönüşür.
#   - Renk tonu kaydırma (hue): yeşili maviye, kırmızıyı turuncuya çevirir.
#     Bayraklarda renk, sınıfı belirleyen en önemli bilgidir.
train_transform = transforms.Compose([
    # Rastgele kırpıp 224'e büyüt: bayrağın bir kısmı veya uzaktan çekim
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
    # Eğik açıdan çekim
    transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
    # Telefonu hafif yamuk tutma
    transforms.RandomRotation(15),
    # Farklı ışık koşulları (hue=0: renk tonu değişmez)
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0),
    # Odak kayması / hareket bulanıklığı
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_split(split, train=False):
    """
    data/processed/<split>/<ülke>/*.png klasör yapısını okur.
    ImageFolder her alt klasörü bir sınıf sayar ve alfabetik sıraya göre
    0, 1, 2, ... numaralarını verir.
    Veri artırma yalnızca train=True olduğunda (eğitim kümesinde) uygulanır.
    """
    tf = train_transform if train else eval_transform
    return datasets.ImageFolder(DATA_DIR / split, transform=tf)
