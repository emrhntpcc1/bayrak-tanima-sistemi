"""
Adım 3 - Test değerlendirmesi
=============================
Eğitilmiş modeli TEST kümesinde bir kez değerlendirir.

Neden "bir kez"?
  Test kümesine bakıp modeli değiştirir, sonra tekrar test edersek, test kümesi
  dolaylı olarak eğitimin parçası olur ve skorlar gerçeği yansıtmaz.
  Bu yüzden betik, sonuç zaten varsa --force verilmeden tekrar çalışmaz.

Üretilen dosyalar (results/<model>/):
  test_metrics.json        Genel ölçütler (accuracy, top-5, macro F1, tahmin süresi)
  per_class.csv            Her ülke için precision / recall / F1
  predictions.csv          Her test görselinin tahmini ve güveni
  confusion_matrix.png     Karışıklık matrisi (72x72)
  top_confusions.png       En çok karıştırılan ülke çiftleri
  confidence_hist.png      Doğru/yanlış tahminlerin güven dağılımı
  precision_recall.png     Precision-Recall eğrisi
  examples_correct.png     Doğru tahmin örnekleri
  examples_wrong.png       Yanlış tahmin örnekleri

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\evaluate.py --model mobilenet_v3
"""

import argparse
import csv
import json
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support)
from torch.utils.data import DataLoader

from data import load_split
from models import MODELS, PROJECT, build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mobilenet_v3", choices=list(MODELS))
    p.add_argument("--force", action="store_true", help="Test sonuçları varsa yine de çalıştır")
    return p.parse_args()


def load_trained_model(name, device):
    """train.py'nin kaydettiği en iyi modeli yükler."""
    ckpt = torch.load(PROJECT / "models" / name / "best.pt", map_location=device, weights_only=False)
    model = build_model(name, num_classes=len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_all(model, loader, device):
    """Tüm test görselleri için 72 sınıfın olasılıklarını döndürür."""
    probs, labels = [], []
    for images, y in loader:
        logits = model(images.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu())  # skorları olasılığa çevir
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def time_single_image(model, device, repeat=50):
    """Uygulamadaki gibi tek görsel için ortalama tahmin süresi (ms)."""
    model = model.to(device)
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(5):  # ısınma
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat * 1000


def plot_confusion(cm, names, path, title):
    # Satırları normalize et: her satır o ülkenin görsellerinin yüzde kaçının nereye gittiğini gösterir
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Tahmin edilen ülke", fontsize=12)
    ax.set_ylabel("Gerçek ülke", fontsize=12)
    ax.set_title(title, fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.03, label="Oran (satır bazında)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_top_confusions(pairs, path, title):
    if not pairs:
        return
    labels = [f"{t} → {p}" for (t, p), _ in pairs]
    counts = [n for _, n in pairs]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(pairs) + 1.2))
    ax.barh(labels[::-1], counts[::-1], color="tab:red")
    ax.set_xlabel("Yanlış tahmin sayısı")
    ax.set_ylabel("Gerçek → Tahmin")
    ax.set_title(title)
    ax.xaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confidence(conf, correct, path, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[correct], bins=bins, alpha=0.7, label=f"Doğru ({correct.sum()})", color="tab:green")
    ax.hist(conf[~correct], bins=bins, alpha=0.8, label=f"Yanlış ({(~correct).sum()})", color="tab:red")
    ax.set_yscale("log")  # yanlışlar az olduğu için logaritmik eksen
    ax.set_xlabel("Modelin güveni (en yüksek olasılık)")
    ax.set_ylabel("Görsel sayısı (log)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_precision_recall(probs, labels, path, title):
    # Çok sınıflı problemde her (görsel, sınıf) çiftini ayrı bir evet/hayır sorusu sayıp
    # tek bir eğri çiziyoruz ("micro-average").
    onehot = np.eye(probs.shape[1])[labels]
    precision, recall, _ = precision_recall_curve(onehot.ravel(), probs.ravel())
    ap = average_precision_score(onehot, probs, average="micro")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"Micro-average (AP = {ap:.3f})")
    ax.set_xlabel("Recall (duyarlılık)")
    ax.set_ylabel("Precision (kesinlik)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return ap


def plot_examples(items, names, path, title, cols=6):
    """items: (görsel yolu, gerçek, tahmin, güven) listesi"""
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 3.0))
    for ax in np.array(axes).ravel():
        ax.axis("off")
    for ax, (img_path, true, pred, conf) in zip(np.array(axes).ravel(), items):
        ax.imshow(Image.open(img_path).convert("RGB"))
        ok = true == pred
        ax.set_title(f"Gerçek: {names[true]}\nTahmin: {names[pred]} ({conf:.0%})",
                     fontsize=8, color="green" if ok else "red")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    out = PROJECT / "results" / args.model
    if (out / "test_metrics.json").exists() and not args.force:
        raise SystemExit("Bu model test kümesinde zaten değerlendirilmiş. "
                         "Bilerek tekrar çalıştırmak için --force ekleyin.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_trained_model(args.model, device)
    names = ckpt["class_names"]

    test_ds = load_split("test")
    assert test_ds.classes == names, "Test klasöründeki ülkeler eğitimdekilerle aynı değil!"
    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2)

    probs, labels = predict_all(model, loader, device)
    preds = probs.argmax(1)
    conf = probs.max(1)
    correct = preds == labels

    # ---------------------------------------------------------- Ölçütler
    top5 = np.argsort(-probs, axis=1)[:, :5]
    top5_acc = np.mean([labels[i] in top5[i] for i in range(len(labels))])
    p, r, f1, support = precision_recall_fscore_support(labels, preds, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0)

    title = f"{args.model} - Test kümesi"
    cm = confusion_matrix(labels, preds, labels=range(len(names)))
    plot_confusion(cm, names, out / "confusion_matrix.png", f"{title} - Karışıklık matrisi")

    pair_counts = Counter((names[t], names[pr]) for t, pr in zip(labels, preds) if t != pr)
    top_pairs = pair_counts.most_common(12)
    plot_top_confusions(top_pairs, out / "top_confusions.png", f"{title} - En sık karışıklıklar")
    plot_confidence(conf, correct, out / "confidence_hist.png", f"{title} - Tahmin güveni")
    ap = plot_precision_recall(probs, labels, out / "precision_recall.png", f"{title} - Precision-Recall")

    paths = [s[0] for s in test_ds.samples]
    rng = np.random.default_rng(0)
    right_idx = rng.choice(np.where(correct)[0], size=min(12, correct.sum()), replace=False)
    wrong_idx = np.where(~correct)[0][np.argsort(-conf[~correct])][:18]  # en emin olduğu yanlışlar önce
    plot_examples([(paths[i], labels[i], preds[i], conf[i]) for i in right_idx], names,
                  out / "examples_correct.png", f"{title} - Doğru tahmin örnekleri")
    plot_examples([(paths[i], labels[i], preds[i], conf[i]) for i in wrong_idx], names,
                  out / "examples_wrong.png", f"{title} - Yanlış tahminler (en emin olunanlar önce)")

    gpu_ms = time_single_image(model, device) if device.type == "cuda" else None
    cpu_ms = time_single_image(model, torch.device("cpu"))

    # ---------------------------------------------------------- Kayıtlar
    with open(out / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "precision", "recall", "f1", "support"])
        for i, n in sorted(enumerate(names), key=lambda x: f1[x[0]]):  # en kötüler üstte
            w.writerow([n, round(p[i], 3), round(r[i], 3), round(f1[i], 3), support[i]])

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "confidence", "correct", "top5"])
        for i in range(len(labels)):
            w.writerow([paths[i].split("processed")[-1].lstrip("\\/"), names[labels[i]], names[preds[i]],
                        round(float(conf[i]), 4), bool(correct[i]), "|".join(names[j] for j in top5[i])])

    metrics = {
        "model": args.model,
        "test_images": int(len(labels)),
        "accuracy": round(float(correct.mean()), 4),
        "top5_accuracy": round(float(top5_acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "micro_average_precision": round(float(ap), 4),
        "errors": int((~correct).sum()),
        "mean_confidence_correct": round(float(conf[correct].mean()), 4),
        "mean_confidence_wrong": round(float(conf[~correct].mean()), 4) if (~correct).any() else None,
        "inference_ms_per_image_gpu": round(gpu_ms, 2) if gpu_ms else None,
        "inference_ms_per_image_cpu": round(cpu_ms, 2),
        "top_confusions": [{"true": t, "pred": pr, "count": n} for (t, pr), n in top_pairs],
        "worst_classes_by_f1": [{"country": names[i], "f1": round(float(f1[i]), 3)}
                                for i in np.argsort(f1)[:8]],
    }
    with open(out / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Test görseli     : {metrics['test_images']}")
    print(f"Accuracy         : {metrics['accuracy']:.4f}")
    print(f"Top-5 accuracy   : {metrics['top5_accuracy']:.4f}")
    print(f"Macro F1         : {metrics['macro_f1']:.4f}")
    print(f"Hata sayısı      : {metrics['errors']}")
    print(f"Tahmin süresi    : GPU {gpu_ms or 0:.1f} ms | CPU {cpu_ms:.1f} ms (tek görsel)")
    print("En sık karışıklıklar:")
    for (t, pr), n in top_pairs:
        print(f"  {t} -> {pr}: {n}")


if __name__ == "__main__":
    main()
