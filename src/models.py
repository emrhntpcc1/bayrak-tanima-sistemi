"""
Model kayıt defteri
===================
Projede kullanılabilecek tüm CNN modelleri burada tanımlı.
Yeni bir model denemek için yalnızca MODELS sözlüğüne bir satır eklemek yeterli;
eğitim, değerlendirme, dışa aktarma ve uygulama kodu değişmez.

Transfer learning fikri:
  Her model önceden ImageNet'te (1,2 milyon görsel, 1000 sınıf) eğitilmiş olarak gelir.
  Kenar, renk, desen gibi genel özellikleri zaten öğrenmiş durumdadır.
  Biz sadece en sondaki sınıflandırma katmanını 1000 sınıf yerine
  72 ülke çıkışı verecek şekilde değiştiriyoruz.
"""

from pathlib import Path

import torch
from torch import nn
from torchvision import models

PROJECT = Path(__file__).resolve().parent.parent

# Önceden eğitilmiş ağırlıklar varsayılan olarak kullanıcı klasörüne iner;
# her şeyin proje içinde kalması için indirme yerini değiştiriyoruz.
torch.hub.set_dir(str(PROJECT / "models" / "pretrained"))


def _mobilenet_v3(num_classes, pretrained):
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    # classifier = [Linear(960->1280), Hardswish, Dropout(0.2), Linear(1280->1000)]
    # Sadece son katmanı değiştiriyoruz: 1280 -> 72
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def _efficientnet_b0(num_classes, pretrained):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    # classifier = [Dropout(0.2), Linear(1280->1000)]
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _densenet121(num_classes, pretrained):
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    # DenseNet'in orijinal sınıflandırıcısında dropout yok; diğerleriyle
    # adil karşılaştırma için aynı oranda (0.2) dropout ekliyoruz.
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.classifier.in_features, num_classes),
    )
    return model


# İsim -> modeli oluşturan fonksiyon
MODELS = {
    "mobilenet_v3": _mobilenet_v3,
    "efficientnet_b0": _efficientnet_b0,
    "densenet121": _densenet121,
}


def build_model(name, num_classes, pretrained=True):
    if name not in MODELS:
        raise ValueError(f"Bilinmeyen model: {name}. Seçenekler: {list(MODELS)}")
    return MODELS[name](num_classes, pretrained)


def set_backbone_trainable(model, trainable):
    """
    Gövdeyi (özellik çıkaran katmanlar) dondurur veya çözer.
    Sınıflandırıcı (model.classifier) her zaman eğitilir.
    Üç modelde de son kısmın adı 'classifier' olduğu için bu fonksiyon hepsinde çalışır.
    """
    for param in model.parameters():
        param.requires_grad = trainable
    for param in model.classifier.parameters():
        param.requires_grad = True
