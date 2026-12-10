"""
Adım 3b - ROC eğrileri (test kümesi)
====================================
evaluate.py, her modelin test sonuçlarını üretirken PR eğrisini çizdi ama ROC
eğrisini çizmedi. Bu betik ROC eğrilerini EK BİR ÖLÇÜT olarak üretir.

Test kümesinin "bir kez" kullanılması ilkesi bozulmaz:
  - Modeller değişmez; train.py'nin kaydettiği aynı best.pt ağırlıkları yüklenir.
  - Hiçbir ayar ya da model seçimi bu sonuçlara göre yapılmaz.
  - Doğruluğun evaluate.py'nin test_metrics.json'ındaki değerle aynı çıktığı
    kontrol edilir (aynı model, aynı veri → aynı tahminler).

Çok sınıflı ROC (one-vs-rest):
  - Micro-average: her (görsel, sınıf) çifti ayrı bir evet/hayır sorusu sayılır,
    tek bir eğri çizilir.
  - Macro-average: 72 sınıfın her biri için ayrı ROC çizilir, eğriler ortak
    FPR ekseninde ortalanır. Her sınıfa eşit ağırlık verir.
AUC değerleri 1'e çok yakın olduğu için ikinci grafikte FPR ekseni log ölçektedir
(farklar ancak düşük yanlış pozitif oranlarında görünür); bu grafikte TPR ekseni
0,9–1 aralığına yakınlaştırılmıştır.

HOG+SVM temel yöntemi kayıtlı bir model dosyası bırakmadığı için burada yoktur;
onunla karşılaştırma results/model_comparison.md tablosundadır.

Üretilen dosyalar:
  results/<model>/roc.png         Model başına micro + macro ROC
  results/<model>/roc_auc.json    Micro/macro AUC ve en düşük AUC'li sınıflar
  results/roc_comparison.png      Üç CNN'in karşılaştırması (doğrusal + log FPR)

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\roc_curves.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from data import load_split
from evaluate import load_trained_model, predict_all
from models import MODELS, PROJECT

GRID = np.logspace(-5, 0, 400)


def roc_for(probs, labels):
    n = probs.shape[1]
    onehot = np.eye(n)[labels]
    fpr_mi, tpr_mi, _ = roc_curve(onehot.ravel(), probs.ravel())
    per_class, tprs = {}, []
    for c in range(n):
        f, t, _ = roc_curve(onehot[:, c], probs[:, c])
        per_class[c] = auc(f, t)
        tprs.append(np.interp(GRID, f, t))
    return {
        "micro": (fpr_mi, tpr_mi, auc(fpr_mi, tpr_mi)),
        "macro": (GRID, np.mean(tprs, axis=0),
                  roc_auc_score(onehot, probs, average="macro", multi_class="ovr")),
        "per_class": per_class,
    }


def draw(ax, curves, log):
    for label, (f, t, a), style in curves:
        ax.plot(np.clip(f, 1e-5, 1) if log else f, t, style, label=f"{label} (AUC = {a:.5f})")
    if log:
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1)
        ax.set_ylim(0.9, 1.002)
        ax.set_xlabel("Yanlış pozitif oranı (FPR, log ölçek)")
    else:
        ax.plot([0, 1], [0, 1], "k:", lw=1, label="Rastgele tahmin (AUC = 0.5)")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Yanlış pozitif oranı (FPR)")
    ax.set_ylabel("Doğru pozitif oranı (TPR / recall)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = load_split("test")
    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    names = test_ds.classes
    results = {}

    for name in MODELS:
        model, _ = load_trained_model(name, device)
        probs, labels = predict_all(model, loader, device)
        acc = float((probs.argmax(1) == labels).mean())
        ref = json.loads((PROJECT / "results" / name / "test_metrics.json").read_text(encoding="utf-8"))
        assert abs(acc - ref["accuracy"]) < 1e-3, f"{name}: doğruluk {acc} ≠ {ref['accuracy']}"
        r = roc_for(probs, labels)
        results[name] = r

        worst = sorted(r["per_class"].items(), key=lambda kv: kv[1])[:5]
        out = {
            "model": name,
            "test_images": int(len(labels)),
            "accuracy_check": round(acc, 4),
            "micro_auc": round(r["micro"][2], 5),
            "macro_auc": round(r["macro"][2], 5),
            "classes_with_auc_1": sum(1 for v in r["per_class"].values() if v >= 0.99999),
            "lowest_auc_classes": [{"country": names[c], "auc": round(v, 5)} for c, v in worst],
        }
        (PROJECT / "results" / name / "roc_auc.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False))

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, log in zip(axes, [False, True]):
            draw(ax, [("Micro-average", r["micro"], "-"), ("Macro-average", r["macro"], "--")], log)
        axes[0].set_title(f"{name} – ROC (test, {len(labels)} görüntü, 72 sınıf)")
        axes[1].set_title(f"{name} – ROC, düşük FPR bölgesi")
        fig.tight_layout()
        fig.savefig(PROJECT / "results" / name / "roc.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    styles = {"mobilenet_v3": "-", "efficientnet_b0": "--", "densenet121": "-."}
    for ax, log in zip(axes, [False, True]):
        draw(ax, [(n, results[n]["micro"], styles[n]) for n in MODELS], log)
    axes[0].set_title("Model karşılaştırması – micro-average ROC (test)")
    axes[1].set_title("Model karşılaştırması – düşük FPR bölgesi (log)")
    fig.tight_layout()
    fig.savefig(PROJECT / "results" / "roc_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
