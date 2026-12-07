"""
Klasik temel yöntem (baseline): HOG + renk öznitelikleri + SVM
==============================================================
CNN modellerinin gerçekten bir şey kazandırıp kazandırmadığını görmek için
derin öğrenme kullanmayan klasik bir bilgisayarla görü yöntemi.

Öznitelikler (her görsel için elle tasarlanmış, öğrenilmeyen):
  1) HOG (Histogram of Oriented Gradients): Gri görüntüde kenarların yönlerini
     8x8 piksellik hücrelerde histogram olarak sayar. Bayraktaki şeritlerin
     yönü, yıldız, hilal, arma gibi şekillerin kenar yapısını yakalar.
  2) HSV renk histogramı: Bayrakları ayıran en güçlü ipucu renklerdir.
     HSV uzayında renk tonu (H) ışık değişimlerinden RGB'ye göre daha az etkilenir.
  3) Küçük renk haritası: Görsel 12x8 piksele küçültülür. Hangi rengin
     bayrağın neresinde olduğunu (ör. üst şerit kırmızı, alt şerit beyaz) kodlar.

Sınıflandırıcı: Standartlaştırma + RBF çekirdekli SVM.
SVM'in C parametresi doğrulama (val) kümesinde seçilir; test kümesi yalnızca
en sonda bir kez kullanılır (CNN'lerle aynı kural). Veri artırma yapılmaz.

HOG numpy ile yazıldı (OpenCV/scikit-image gerekmesin diye); Dalal & Triggs (2005)
tanımını izler: 9 yön kutusu, 8x8 hücre, 2x2 hücrelik bloklar, L2-Hys normalizasyonu.

Üretilen dosyalar (results/hog_svm/):
  train_summary.json, test_metrics.json, per_class.csv, predictions.csv,
  confusion_matrix.png
Bu dosyalar compare_models.py tarafından okunur.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\baseline_classic.py
"""

import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import DATA_DIR
from models import PROJECT

NAME = "hog_svm"
RESULT_DIR = PROJECT / "results" / NAME

HOG_SIZE = (96, 64)      # (genişlik, yükseklik): bayrakların çoğu ~3:2 oranlı
CELL = 8
BINS = 9
HSV_BINS = (16, 4, 4)    # renk tonuna daha fazla kutu: ayırt edici olan o
TINY_SIZE = (12, 8)
C_GRID = [1, 3, 10, 30, 100]


# --------------------------------------------------------------------- Öznitelikler
def hog(gray):
    """gray: (H, W) float dizisi, 0-1 aralığında. HOG öznitelik vektörü döndürür."""
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]       # [-1, 0, 1] türev filtresi
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180      # işaretsiz yön: 0-180 derece

    h, w = gray.shape
    ch, cw = h // CELL, w // CELL
    # Her pikselin büyüklüğünü iki komşu yön kutusuna doğrusal olarak paylaştır
    pos = ang / (180 / BINS) - 0.5
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    lo %= BINS
    hi = (lo + 1) % BINS
    cells = np.zeros((ch, cw, BINS))
    cy = (np.arange(h) // CELL)[:, None].repeat(w, 1)
    cx = (np.arange(w) // CELL)[None, :].repeat(h, 0)
    np.add.at(cells, (cy, cx, lo), mag * (1 - frac))
    np.add.at(cells, (cy, cx, hi), mag * frac)

    # 2x2 hücrelik bloklar, L2-Hys normalizasyonu (ışık/kontrast değişimine dayanıklılık)
    blocks = []
    for y in range(ch - 1):
        for x in range(cw - 1):
            v = cells[y:y + 2, x:x + 2].ravel()
            v = v / np.sqrt((v ** 2).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v ** 2).sum() + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks)


def extract(path):
    img = Image.open(path).convert("RGB")
    gray = np.asarray(img.convert("L").resize(HOG_SIZE, Image.BILINEAR), dtype=np.float32) / 255
    f_hog = hog(gray)

    hsv = np.asarray(img.resize(HOG_SIZE, Image.BILINEAR).convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=HSV_BINS, range=[(0, 256)] * 3)
    f_hsv = np.sqrt(hist.ravel() / hsv.shape[0])     # karekök: baskın rengin etkisini yumuşatır

    f_tiny = np.asarray(img.resize(TINY_SIZE, Image.BILINEAR), dtype=np.float32).ravel() / 255
    return np.concatenate([f_hog, f_hsv, f_tiny]).astype(np.float32)


def load(split, class_names=None):
    root = DATA_DIR / split
    if class_names is None:
        class_names = sorted(d.name for d in root.iterdir() if d.is_dir())
    X, y, paths = [], [], []
    for i, c in enumerate(class_names):
        for p in sorted((root / c).glob("*.png")):
            X.append(extract(p))
            y.append(i)
            paths.append(p)
    return np.stack(X), np.array(y), paths, class_names


# ------------------------------------------------------------------------ Ana akış
def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("Öznitelikler çıkarılıyor...")
    X_tr, y_tr, _, names = load("train")
    X_va, y_va, _, _ = load("val", names)
    print(f"Eğitim {len(y_tr)} | doğrulama {len(y_va)} | sınıf {len(names)} | "
          f"öznitelik boyutu {X_tr.shape[1]}")

    # C parametresini doğrulama kümesinde seç
    best = None
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale"))
        clf.fit(X_tr, y_tr)
        acc = (clf.predict(X_va) == y_va).mean()
        print(f"  C={C:<4} doğrulama doğruluğu {acc:.4f}")
        if best is None or acc > best[1]:
            best = (C, acc, clf)
    C, val_acc, clf = best
    train_minutes = (time.time() - t_start) / 60
    print(f"Seçilen C={C} (val acc {val_acc:.4f})")

    # Test kümesi: bir kez
    X_te, y_te, paths, _ = load("test", names)
    t0 = time.perf_counter()
    feats = np.stack([extract(p) for p in paths])           # süreye öznitelik çıkarımı dahil
    scores = clf.decision_function(feats)
    ms_cpu = (time.perf_counter() - t0) * 1000 / len(paths)
    pred = scores.argmax(1)
    top5 = np.argsort(-scores, 1)[:, :5]

    acc = float((pred == y_te).mean())
    top5_acc = float(np.mean([y in t for y, t in zip(y_te, top5)]))
    p, r, f1, sup = precision_recall_fscore_support(y_te, pred, labels=range(len(names)), zero_division=0)
    errors = int((pred != y_te).sum())

    pairs = {}
    for t, q in zip(y_te, pred):
        if t != q:
            pairs[(names[t], names[q])] = pairs.get((names[t], names[q]), 0) + 1
    top_conf = sorted(pairs.items(), key=lambda kv: -kv[1])[:10]

    n_sv = int(clf[-1].support_.shape[0])
    summary = {
        "model": NAME,
        "method": "classical",
        "description": "HOG + HSV histogramı + 12x8 renk haritası, RBF SVM",
        "feature_dim": int(X_tr.shape[1]),
        "support_vectors": n_sv,
        "parameters_million": None,
        "device": "CPU",
        "best_epoch": None,
        "best_val_acc": round(float(val_acc), 4),
        "training_minutes": round(train_minutes, 1),
        "hyperparameters": {"C": C, "C_grid": C_GRID, "kernel": "rbf", "gamma": "scale",
                            "hog_size": HOG_SIZE, "cell": CELL, "bins": BINS,
                            "hsv_bins": HSV_BINS, "tiny_size": TINY_SIZE},
    }
    metrics = {
        "model": NAME,
        "test_images": len(y_te),
        "accuracy": round(acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "macro_precision": round(float(p.mean()), 4),
        "macro_recall": round(float(r.mean()), 4),
        "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
        "errors": errors,
        "inference_ms_per_image_gpu": None,
        "inference_ms_per_image_cpu": round(ms_cpu, 2),
        "top_confusions": [{"true": a, "pred": b, "count": n} for (a, b), n in top_conf],
    }
    with open(RESULT_DIR / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(RESULT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(RESULT_DIR / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "precision", "recall", "f1", "support"])
        for i, n in enumerate(names):
            w.writerow([n, round(p[i], 3), round(r[i], 3), round(f1[i], 3), sup[i]])
    with open(RESULT_DIR / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "correct", "top5"])
        for path, t, q, t5 in zip(paths, y_te, pred, top5):
            w.writerow([str(path.relative_to(DATA_DIR)), names[t], names[q], int(t == q),
                        int(t in t5)])

    cm = confusion_matrix(y_te, pred, labels=range(len(names))).astype(float)
    cm /= cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set_xlabel("Tahmin edilen ülke")
    ax.set_ylabel("Gerçek ülke")
    ax.set_title(f"HOG + SVM - Karışıklık matrisi (test, satır normalize) | doğruluk %{acc * 100:.2f}")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\nTest: doğruluk {acc:.4f} | top-5 {top5_acc:.4f} | macro F1 {metrics['macro_f1']:.4f} | "
          f"hata {errors}/{len(y_te)} | CPU {ms_cpu:.1f} ms/görsel")
    print(f"Kaydedildi: {RESULT_DIR}")


if __name__ == "__main__":
    main()
