"""
Adım 0b - Veri seti tanıtımı ve veri kalitesi analizi
=====================================================
Temizlenmiş ve bölünmüş veri setinin (data/processed/train|val|test)
özelliklerini ve kalite sorunlarını ölçer. Model kullanılmaz; yalnızca
görüntülerin kendisine bakılır.

Ölçülenler
  1) Tanıtıcı bilgiler: görüntü sayısı, dosya formatı, renk modu / kanal
     sayısı, çözünürlük, en-boy oranı, dosya boyutu, EXIF (kamera) bilgisi
  2) Sınıf dağılımı: her ülkenin train / val / test sayıları, dengesizlik oranı
  3) Kalite ölçüleri (karşılaştırılabilir olsun diye 224x224'e küçültülmüş
     gri görüntü üzerinde, modelin gördüğü boyutta):
       - Keskinlik  : Laplacian varyansı (düşük = bulanık)
       - Parlaklık  : ortalama gri seviye (düşük = karanlık, yüksek = aşırı pozlama)
       - Kontrast   : gri seviyelerin standart sapması
       - Doygunluk  : HSV'de ortalama S (düşük = soluk/grimsi renkler)
       - Gürültü    : Immerkær (1996) hızlı gürültü tahmini (sigma, gri seviye)
       - Kırpılma   : 0'a veya 255'e yapışmış piksel oranı (patlamış/ezilmiş bölgeler)
  4) Kanal istatistikleri: veri setinin R, G, B ortalaması ve std'si
     (ImageNet normalizasyonunun bu veriye uygun olup olmadığını görmek için)

Eşikler (yaygın kullanılan kaba değerler, kesin kural değildir):
  bulanık      : Laplacian varyansı < 100
  karanlık     : parlaklık < 50
  aşırı pozlama: parlaklık > 205
  düşük kontrast: kontrast < 25
  gürültülü    : sigma > 5
  kırpılma     : piksellerin %20'sinden fazlası 0 veya 255

Üretilen dosyalar (results/veri_analizi/):
  image_stats.csv          Her görselin özellikleri ve kalite ölçüleri
  class_distribution.csv   Ülke x bölüm sayıları
  summary.json             Özet sayılar
  class_distribution.png   Sınıf dağılımı grafiği
  resolution.png           Çözünürlük ve en-boy oranı dağılımı
  quality_hist.png         Kalite ölçülerinin histogramları (eşiklerle)
  channel_hist.png         R, G, B yoğunluk histogramları
  low_quality_examples.png Her sorun türünden en uç örnekler
  random_examples.png      Rastgele örnekler (veri setinin görünüşü)

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\data_quality.py
"""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "data" / "processed"
OUT_DIR = PROJECT / "results" / "veri_analizi"
SPLITS = ["train", "val", "test"]
SIZE = 224
SEED = 42

THRESHOLDS = {
    "blurry": ("blur", "<", 100, "Bulanık (Laplacian var < 100)"),
    "dark": ("brightness", "<", 50, "Karanlık (parlaklık < 50)"),
    "overexposed": ("brightness", ">", 205, "Aşırı pozlama (parlaklık > 205)"),
    "low_contrast": ("contrast", "<", 25, "Düşük kontrast (std < 25)"),
    "noisy": ("noise", ">", 5, "Gürültülü (sigma > 5)"),
    "clipped": ("clipped", ">", 0.20, "Kırpılma (>%20 piksel 0/255)"),
}

QUALITY = [
    ("blur", "Keskinlik (Laplacian varyansı, log ölçek)", "blurry"),
    ("brightness", "Parlaklık (ortalama gri, 0-255)", "dark|overexposed"),
    ("contrast", "Kontrast (gri std)", "low_contrast"),
    ("saturation", "Renk doygunluğu (HSV S, 0-255)", None),
    ("noise", "Gürültü tahmini (sigma, Immerkær)", "noisy"),
    ("clipped", "Kırpılmış piksel oranı (0 veya 255)", "clipped"),
]


def laplacian(gray):
    return (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
            + gray[1:-1, :-2] + gray[1:-1, 2:])


def noise_sigma(gray):
    """Immerkær (1996): Laplacian farkı maskesiyle görüntü gürültüsünün std tahmini."""
    h, w = gray.shape
    m = (gray[:-2, :-2] - 2 * gray[:-2, 1:-1] + gray[:-2, 2:]
         - 2 * gray[1:-1, :-2] + 4 * gray[1:-1, 1:-1] - 2 * gray[1:-1, 2:]
         + gray[2:, :-2] - 2 * gray[2:, 1:-1] + gray[2:, 2:])
    return float(np.abs(m).sum() * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def analyse(path):
    img = Image.open(path)
    info = {
        "format": img.format,
        "mode": img.mode,
        "channels": len(img.getbands()),
        "width": img.width,
        "height": img.height,
        "file_kb": path.stat().st_size / 1024,
        "has_exif": bool(img.getexif()),
    }
    rgb = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    info.update({
        "blur": float(laplacian(gray).var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "saturation": float(hsv[..., 1].mean()),
        "noise": noise_sigma(gray),
        "clipped": float(((arr <= 2) | (arr >= 253)).all(axis=2).mean()),
    })
    return info, arr


def flags_for(row):
    out = []
    for key, (field, op, thr, _) in THRESHOLDS.items():
        v = row[field]
        if (op == "<" and v < thr) or (op == ">" and v > thr):
            out.append(key)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    ch_sum = {s: np.zeros(3) for s in SPLITS}
    ch_sq = {s: np.zeros(3) for s in SPLITS}
    ch_hist = np.zeros((3, 256))
    n_px = {s: 0 for s in SPLITS}

    for split in SPLITS:
        files = sorted((DATA_DIR / split).glob("*/*.*"))
        print(f"{split}: {len(files)} görsel")
        for i, f in enumerate(files):
            info, arr = analyse(f)
            info.update({"split": split, "country": f.parent.name,
                         "file": str(f.relative_to(DATA_DIR))})
            info["issues"] = ";".join(flags_for(info))
            rows.append(info)
            px = arr.reshape(-1, 3) / 255.0
            ch_sum[split] += px.sum(0)
            ch_sq[split] += (px ** 2).sum(0)
            n_px[split] += len(px)
            if split == "train":
                for c in range(3):
                    ch_hist[c] += np.bincount(arr[..., c].astype(np.uint8).ravel(), minlength=256)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(files)}")

    # ------------------------------------------------------------- CSV'ler
    fields = ["split", "country", "file", "format", "mode", "channels", "width", "height",
              "file_kb", "has_exif", "blur", "brightness", "contrast", "saturation",
              "noise", "clipped", "issues"]
    with open(OUT_DIR / "image_stats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in fields})

    counts = defaultdict(Counter)
    for r in rows:
        counts[r["country"]][r["split"]] += 1
    countries = sorted(counts, key=lambda c: -sum(counts[c].values()))
    with open(OUT_DIR / "class_distribution.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["country"] + SPLITS + ["total"])
        for c in countries:
            w.writerow([c] + [counts[c][s] for s in SPLITS] + [sum(counts[c].values())])

    # ------------------------------------------------------------- Özet
    totals = [sum(counts[c].values()) for c in countries]
    widths = np.array([r["width"] for r in rows])
    heights = np.array([r["height"] for r in rows])
    issue_counts = Counter(k for r in rows for k in r["issues"].split(";") if k)

    def stats(a):
        a = np.asarray(a, dtype=float)
        return {"min": round(float(a.min()), 2), "median": round(float(np.median(a)), 2),
                "mean": round(float(a.mean()), 2), "max": round(float(a.max()), 2)}

    channel = {}
    for s in SPLITS:
        mean = ch_sum[s] / n_px[s]
        std = np.sqrt(ch_sq[s] / n_px[s] - mean ** 2)
        channel[s] = {"mean_rgb": [round(float(x), 3) for x in mean],
                      "std_rgb": [round(float(x), 3) for x in std]}

    summary = {
        "n_images": len(rows),
        "n_classes": len(countries),
        "per_split": {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS},
        "formats": dict(Counter(r["format"] for r in rows)),
        "modes": dict(Counter(r["mode"] for r in rows)),
        "channels_after_conversion": 3,
        "with_exif": sum(r["has_exif"] for r in rows),
        "width": stats(widths),
        "height": stats(heights),
        "aspect_ratio": stats(widths / heights),
        "megapixels": stats(widths * heights / 1e6),
        "smaller_than_224": int(((widths < SIZE) | (heights < SIZE)).sum()),
        "file_kb": stats([r["file_kb"] for r in rows]),
        "images_per_class": {"min": min(totals), "max": max(totals),
                             "mean": round(float(np.mean(totals)), 1),
                             "imbalance_ratio_max_min": round(max(totals) / min(totals), 2),
                             "min_class": countries[-1], "max_class": countries[0]},
        "quality": {q: stats([r[q] for r in rows]) for q, _, _ in QUALITY},
        "issue_counts": {k: issue_counts.get(k, 0) for k in THRESHOLDS},
        "images_with_any_issue": sum(1 for r in rows if r["issues"]),
        "channel_stats_0_1": channel,
        "imagenet_mean_rgb": [0.485, 0.456, 0.406],
        "imagenet_std_rgb": [0.229, 0.224, 0.225],
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------- Grafikler
    # 1) Sınıf dağılımı
    fig, ax = plt.subplots(figsize=(18, 6))
    x = np.arange(len(countries))
    bottom = np.zeros(len(countries))
    colors = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
    for s in SPLITS:
        v = np.array([counts[c][s] for c in countries])
        ax.bar(x, v, bottom=bottom, label=s, color=colors[s])
        bottom += v
    ax.axhline(np.mean(totals), color="k", ls="--", lw=1, label=f"ortalama ({np.mean(totals):.1f})")
    ax.set_xticks(x)
    ax.set_xticklabels(countries, rotation=90, fontsize=8)
    ax.set_xlabel("Ülke (sınıf)")
    ax.set_ylabel("Görüntü sayısı")
    ax.set_title(f"Sınıf dağılımı – {len(rows)} görüntü, {len(countries)} sınıf "
                 f"(en az {min(totals)}, en çok {max(totals)}, oran {max(totals)/min(totals):.2f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_distribution.png", dpi=130)
    plt.close(fig)

    # 2) Çözünürlük
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(widths, heights, s=4, alpha=0.4)
    axes[0].axvline(SIZE, color="r", ls="--", lw=1)
    axes[0].axhline(SIZE, color="r", ls="--", lw=1, label="224 px (model girdisi)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Genişlik (piksel, log)")
    axes[0].set_ylabel("Yükseklik (piksel, log)")
    axes[0].set_title("Orijinal çözünürlükler")
    axes[0].legend()
    axes[1].hist(widths / heights, bins=60, color="#4C72B0")
    axes[1].axvline(1.0, color="r", ls="--", lw=1, label="kare (1:1)")
    axes[1].set_xlabel("En-boy oranı (genişlik / yükseklik)")
    axes[1].set_ylabel("Görüntü sayısı")
    axes[1].set_title("En-boy oranı dağılımı")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "resolution.png", dpi=130)
    plt.close(fig)

    # 3) Kalite histogramları
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (field, title, issue) in zip(axes.ravel(), QUALITY):
        v = np.array([r[field] for r in rows])
        if field == "blur":
            ax.hist(np.log10(v + 1), bins=60, color="#4C72B0")
            ax.set_xlabel("log10(Laplacian varyansı)")
        else:
            ax.hist(v, bins=60, color="#4C72B0")
            ax.set_xlabel(title.split("(")[0].strip())
        if issue:
            for key in issue.split("|"):
                f_, _, thr, label = THRESHOLDS[key]
                xthr = np.log10(thr + 1) if field == "blur" else thr
                ax.axvline(xthr, color="r", ls="--", lw=1.2,
                           label=f"{label}: {issue_counts.get(key, 0)}")
            ax.legend(fontsize=8)
        ax.set_ylabel("Görüntü sayısı")
        ax.set_title(title)
    fig.suptitle(f"Görüntü kalitesi ölçüleri (tüm veri, {len(rows)} görüntü, 224×224 gri üzerinde)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "quality_hist.png", dpi=130)
    plt.close(fig)

    # 4) Kanal histogramları
    fig, ax = plt.subplots(figsize=(10, 5))
    for c, (name, col) in enumerate(zip("RGB", ["#d62728", "#2ca02c", "#1f77b4"])):
        ax.plot(np.arange(256), ch_hist[c] / ch_hist[c].sum(), color=col,
                label=f"{name}  ort={channel['train']['mean_rgb'][c]:.3f}  std={channel['train']['std_rgb'][c]:.3f}")
    ax.set_xlabel("Piksel yoğunluğu (0-255)")
    ax.set_ylabel("Oran")
    ax.set_title("Eğitim kümesi R, G, B yoğunluk histogramları "
                 "(ImageNet ort = 0.485 / 0.456 / 0.406)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "channel_hist.png", dpi=130)
    plt.close(fig)

    # 5) Uç örnekler: her ölçüden en kötü 6 görüntü
    extremes = [
        ("En bulanık", "blur", False),
        ("En karanlık", "brightness", False),
        ("En parlak", "brightness", True),
        ("En düşük kontrast", "contrast", False),
        ("En soluk renk", "saturation", False),
        ("En gürültülü", "noise", True),
    ]
    k = 6
    fig, axes = plt.subplots(len(extremes), k, figsize=(k * 2.4, len(extremes) * 2.6))
    for i, (title, field, desc) in enumerate(extremes):
        sel = sorted(rows, key=lambda r: r[field], reverse=desc)[:k]
        for j, r in enumerate(sel):
            ax = axes[i, j]
            ax.imshow(Image.open(DATA_DIR / r["file"]).convert("RGB"))
            ax.set_title(f"{r['country']}\n{field}={r[field]:.1f}", fontsize=8)
            ax.axis("off")
        axes[i, 0].text(-0.15, 0.5, title, transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=10, fontweight="bold")
    fig.suptitle("Kalite ölçülerine göre en uç örnekler")
    fig.tight_layout(rect=[0.02, 0, 1, 0.97])
    fig.savefig(OUT_DIR / "low_quality_examples.png", dpi=110)
    plt.close(fig)

    # 6) Rastgele örnekler
    rng = random.Random(SEED)
    sample = rng.sample(rows, 24)
    fig, axes = plt.subplots(4, 6, figsize=(15, 10))
    for ax, r in zip(axes.ravel(), sample):
        ax.imshow(Image.open(DATA_DIR / r["file"]).convert("RGB"))
        ax.set_title(f"{r['country']} ({r['width']}×{r['height']})", fontsize=8)
        ax.axis("off")
    fig.suptitle("Veri setinden rastgele örnekler (etiket ve orijinal çözünürlük)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "random_examples.png", dpi=110)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
