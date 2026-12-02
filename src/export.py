"""
Adım 4 - Modeli ONNX formatına aktarma
======================================
ONNX (Open Neural Network Exchange), farklı platformlarda çalışabilen ortak bir
model formatıdır. PyTorch'a bağımlı olmadan onnxruntime ile sunucuda,
telefonda veya tarayıcıda çalıştırılabilir.

Üretilen dosyalar (models/<model>/):
  model.onnx        Modelin kendisi (ağırlıklar + hesaplama grafiği)
  model_info.json   Giriş boyutu, normalizasyon değerleri ve ülke isimleri
--to-app verilirse bu iki dosya uygulamanın kullandığı app/model/ klasörüne de kopyalanır.

Doğrulama:
  Doğrulama (val) kümesindeki tüm görseller iki yoldan geçirilir:
    1) PyTorch modeli + torchvision ön işlemesi (eğitimdeki yol)
    2) ONNX modeli + numpy ön işlemesi (uygulamadaki yol)
  İki yolun aynı tahmini verdiği kontrol edilir.
  (Test kümesi kullanılmaz; o yalnızca evaluate.py içindir.)

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\export.py --model mobilenet_v3 --to-app
"""

import argparse
import json
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image

from data import eval_transform, load_split
from evaluate import load_trained_model
from models import MODELS, PROJECT

# Tahminci uygulamanın klasöründe duruyor; uygulamanın kullandığı kodun aynısını doğruluyoruz
sys.path.insert(0, str(PROJECT / "app"))
from onnx_predictor import FlagPredictor  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mobilenet_v3", choices=list(MODELS))
    p.add_argument("--to-app", action="store_true", help="Modeli app/model/ klasörüne de kopyala")
    return p.parse_args()


def main():
    args = parse_args()
    model_dir = PROJECT / "models" / args.model
    model, ckpt = load_trained_model(args.model, torch.device("cpu"))
    size = ckpt["img_size"]

    # ------------------------------------------------------- 1) Dışa aktar
    # ONNX, modeli örnek bir girdiyle çalıştırıp hangi işlemlerin yapıldığını kaydeder.
    dummy = torch.randn(1, 3, size, size)
    onnx_path = model_dir / "model.onnx"
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        input_names=["image"], output_names=["logits"],
        dynamic_shapes=None,
        external_data=False,  # tüm ağırlıklar tek dosyada olsun
    )

    info = {
        "model_name": args.model,
        "input_name": "image",
        "input_shape": [1, 3, size, size],
        "img_size": size,
        "resize": "bilinear",
        "color": "RGB",
        "scale": "piksel / 255",
        "mean": ckpt["mean"],
        "std": ckpt["std"],
        "output": "logits (softmax uygulanmamış), sınıf sırası class_names ile aynı",
        "class_names": ckpt["class_names"],
        "trained_epoch": ckpt["epoch"],
        "val_acc": round(ckpt["val_acc"], 4),
    }
    with open(model_dir / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    size_mb = onnx_path.stat().st_size / 1024**2
    print(f"ONNX modeli: {onnx_path.relative_to(PROJECT)} ({size_mb:.1f} MB)")

    # ----------------------------------------------------- 2) Doğrula
    predictor = FlagPredictor(model_dir)
    val_ds = load_split("val")
    agree, max_diff, onnx_times = 0, 0.0, []
    with torch.no_grad():
        for path, _ in val_ds.samples:
            image = Image.open(path)
            # Yol 1: PyTorch + torchvision
            x = eval_transform(image.convert("RGB")).unsqueeze(0)
            torch_probs = torch.softmax(model(x), dim=1)[0].numpy()
            # Yol 2: ONNX + numpy (uygulamadaki kod)
            t0 = time.perf_counter()
            onnx_top = predictor.predict(image, top_k=len(predictor.class_names))
            onnx_times.append(time.perf_counter() - t0)
            onnx_probs = np.zeros_like(torch_probs)
            for name, prob in onnx_top:
                onnx_probs[predictor.class_names.index(name)] = prob

            agree += int(torch_probs.argmax() == onnx_probs.argmax())
            max_diff = max(max_diff, float(np.abs(torch_probs - onnx_probs).max()))

    n = len(val_ds)
    ms = np.mean(onnx_times) * 1000
    print(f"Doğrulama ({n} val görseli):")
    print(f"  Aynı tahmin oranı          : {agree}/{n} ({agree / n:.2%})")
    print(f"  En büyük olasılık farkı    : {max_diff:.5f}")
    print(f"  ONNX tahmin süresi (CPU)   : {ms:.1f} ms/görsel (ön işleme dahil)")

    report = {"onnx_size_mb": round(size_mb, 2), "val_images": n,
              "same_prediction_rate": round(agree / n, 4),
              "max_probability_difference": round(max_diff, 6),
              "onnx_cpu_ms_per_image_with_preprocessing": round(ms, 2)}
    with open(PROJECT / "results" / args.model / "export_check.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if args.to_app:
        if agree != n:
            raise SystemExit("ONNX ve PyTorch tahminleri farklı; uygulamaya kopyalanmadı.")
        app_model = PROJECT / "app" / "model"
        app_model.mkdir(parents=True, exist_ok=True)
        for name in ["model.onnx", "model_info.json"]:
            shutil.copy2(model_dir / name, app_model / name)
        print(f"Uygulamaya kopyalandı: {app_model.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
