"""
Adım 7 - Hata analizi: hatalar hangi görüntü koşullarında yoğunlaşıyor?
======================================================================
İki bölümden oluşur.

A) Test görsellerinin kendi koşulları
   Her test görseli için basit görüntü kalitesi ölçüleri hesaplanır:
     - Bulanıklık  : Laplacian varyansı (düşük = bulanık; kenarlar yumuşak)
     - Parlaklık   : Ortalama gri seviye (düşük = karanlık, yüksek = aşırı pozlanmış)
     - Kontrast    : Gri seviyelerin standart sapması
     - Doygunluk   : HSV'de ortalama S (düşük = soluk/grimsi renkler)
   Görseller her ölçüye göre 4 eşit gruba (çeyreklik) ayrılır ve her grupta
   hata oranı ile ortalama güven hesaplanır. Hatalar evaluate.py'nin yazdığı
   predictions.csv'den okunur.

B) Kontrollü bozma testi (robustness)
   Test kümesindeki hata sayısı az olduğu için koşulların etkisini istatistiksel
   olarak ölçmek zor. Bu yüzden test görselleri bilinçli olarak ve artan
   şiddette bozulur, doğruluğun ne kadar düştüğü ölçülür:
     ışık (karartma / aşırı pozlama), açı (döndürme, perspektif),
     ölçek (bayrağın kadrajda küçük kalması), bulanıklık, gürültü,
     örtüşme (bayrağın bir kısmının kapanması)
   Bu bölüm model seçimi veya ayar için KULLANILMAZ; yalnızca eğitimi bitmiş
   modelin sınırlılıklarını göstermek için yapılan bir analizdir.

Üretilen dosyalar (results/<model>/):
  image_quality.csv       Her test görselinin kalite ölçüleri + doğru/yanlış
  error_by_condition.csv  Çeyreklik gruplarına göre hata oranları
  error_by_condition.png
  robustness.csv          Bozma türü x şiddet -> doğruluk
  robustness.png

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\error_analysis.py --model mobilenet_v3
"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torchvision.transforms import functional as TF

from data import DATA_DIR, eval_transform
from evaluate import load_trained_model
from models import MODELS, PROJECT

METRICS = [
    # (alan, grafik başlığı, açıklama)
    ("blur", "Keskinlik (Laplacian varyansı)", "düşük = bulanık"),
    ("brightness", "Parlaklık (ortalama gri)", "düşük = karanlık"),
    ("contrast", "Kontrast (gri std)", "düşük = düz/soluk"),
    ("saturation", "Renk doygunluğu (HSV S)", "düşük = grimsi"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mobilenet_v3", choices=list(MODELS))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# -------------------------------------------------------------- A) Kalite ölçüleri
def quality(pil):
    gray = np.asarray(pil.convert("L"), dtype=np.float32)
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    hsv = np.asarray(pil.convert("HSV"), dtype=np.float32)
    return {
        "blur": float(lap.var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "saturation": float(hsv[..., 1].mean()),
    }


# ------------------------------------------------------------- B) Bozma işlemleri
def darken(img, s):        return ImageEnhance.Brightness(img).enhance(s)
def overexpose(img, s):    return ImageEnhance.Brightness(img).enhance(s)
def rotate(img, s):        return img.rotate(s, resample=Image.BILINEAR, fillcolor=(128, 128, 128))
def gaussian_blur(img, s): return img.filter(ImageFilter.GaussianBlur(s))


def perspective(img, s):
    w, h = img.size
    d = int(s * w)
    start = [[0, 0], [w, 0], [w, h], [0, h]]
    end = [[d, d // 2], [w - d, 0], [w - d, h], [d, h - d // 2]]
    return TF.perspective(img, start, end, fill=(128, 128, 128))


def scale_down(img, s):
    """Bayrak kadrajın yalnızca s oranını kaplar (uzaktan çekim); kalan yer gri arka plan."""
    w, h = img.size
    small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (w, h), (128, 128, 128))
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    return canvas


def noise(img, s, rng):
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, s, (img.height, img.width, 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def occlude(img, s, rng):
    """Görüntünün s oranı kadar alanı gri bir dikdörtgenle kapatılır (direk, el, nesne)."""
    w, h = img.size
    side = int(np.sqrt(s) * w)
    x = rng.integers(0, w - side + 1)
    y = rng.integers(0, h - side + 1)
    out = img.copy()
    ImageDraw.Draw(out).rectangle([x, y, x + side, y + side], fill=(128, 128, 128))
    return out


CORRUPTIONS = [
    # (ad, koşul grubu, fonksiyon, şiddetler, şiddet etiketi)
    ("Karartma", "Işık", darken, [1.0, 0.7, 0.5, 0.35, 0.2], "parlaklık çarpanı"),
    ("Aşırı pozlama", "Işık", overexpose, [1.0, 1.3, 1.6, 2.0, 2.5], "parlaklık çarpanı"),
    ("Döndürme", "Açı", rotate, [0, 10, 20, 30, 45], "derece"),
    ("Perspektif", "Açı", perspective, [0, 0.1, 0.2, 0.3, 0.4], "bozulma oranı"),
    ("Küçük ölçek", "Ölçek", scale_down, [1.0, 0.7, 0.5, 0.35, 0.25], "kadrajdaki oran"),
    ("Bulanıklık", "Bulanıklık", gaussian_blur, [0, 1, 2, 4, 6], "Gauss sigma (px)"),
    ("Gürültü", "Gürültü", noise, [0, 10, 25, 40, 60], "gürültü std"),
    ("Örtme", "Örtüşme", occlude, [0, 0.1, 0.2, 0.35, 0.5], "kapatılan alan oranı"),
]


@torch.no_grad()
def accuracy(model, images, labels, device, bs):
    correct = 0
    for i in range(0, len(images), bs):
        x = torch.stack([eval_transform(im) for im in images[i:i + bs]]).to(device)
        correct += (model(x).argmax(1).cpu() == torch.tensor(labels[i:i + bs])).sum().item()
    return correct / len(images)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_trained_model(args.model, device)
    names = ckpt["class_names"]
    idx = {n: i for i, n in enumerate(names)}
    out_dir = PROJECT / "results" / args.model

    with open(out_dir / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    images = [Image.open(DATA_DIR / r["image"].replace("\\", "/")).convert("RGB") for r in rows]
    labels = [idx[r["true"]] for r in rows]

    # ======================================================== A) Koşullar
    for r, im in zip(rows, images):
        r.update(quality(im))
        r["wrong"] = r["correct"] == "False"
        r["confidence"] = float(r["confidence"])
    with open(out_dir / "image_quality.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "correct", "confidence"] + [m for m, _, _ in METRICS])
        for r in rows:
            w.writerow([r["image"], r["true"], r["pred"], r["correct"], r["confidence"]]
                       + [round(r[m], 2) for m, _, _ in METRICS])

    table = []
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 4))
    overall = np.mean([r["wrong"] for r in rows])
    for ax, (m, title, hint) in zip(axes, METRICS):
        vals = np.array([r[m] for r in rows])
        edges = np.quantile(vals, [0, 0.25, 0.5, 0.75, 1])
        group = np.clip(np.searchsorted(edges, vals, side="right") - 1, 0, 3)
        rates, labels_q = [], []
        for g in range(4):
            sel = [r for r, gg in zip(rows, group) if gg == g]
            n_wrong = sum(r["wrong"] for r in sel)
            rate = n_wrong / len(sel)
            conf = np.mean([r["confidence"] for r in sel])
            label = f"Ç{g + 1}\n{edges[g]:.0f}-{edges[g + 1]:.0f}"
            rates.append(rate * 100)
            labels_q.append(label)
            table.append([m, f"Q{g + 1}", round(edges[g], 1), round(edges[g + 1], 1), len(sel),
                          n_wrong, round(rate * 100, 2), round(conf, 3)])
        bars = ax.bar(labels_q, rates, color="#4C72B0")
        for b, (_, _, _, _, n, nw, _, _) in zip(bars, table[-4:]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{nw}/{n}",
                    ha="center", va="bottom", fontsize=8)
        ax.axhline(overall * 100, color="gray", ls="--", lw=1, label=f"genel %{overall * 100:.1f}")
        ax.set_title(f"{title}\n({hint})", fontsize=9)
        ax.set_xlabel("Çeyreklik grubu (değer aralığı)", fontsize=8)
        ax.set_ylabel("Hata oranı (%)")
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    fig.suptitle(f"{args.model} - Test görsellerinin koşullarına göre hata oranı "
                 f"(toplam {sum(r['wrong'] for r in rows)} hata / {len(rows)} görsel)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "error_by_condition.png", dpi=150)
    plt.close(fig)
    with open(out_dir / "error_by_condition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "quartile", "min", "max", "images", "errors", "error_rate_pct",
                    "mean_confidence"])
        w.writerows(table)
    print(f"A) Koşullara göre hata oranı: {out_dir / 'error_by_condition.png'}")

    # ======================================================== B) Bozma testi
    results = []
    for name, cond, fn, levels, unit in CORRUPTIONS:
        accs = []
        for s in levels:
            rng = np.random.default_rng(args.seed)   # her şiddette aynı rastgelelik
            if fn in (noise, occlude):
                imgs = [fn(im, s, rng) for im in images]
            else:
                imgs = [fn(im, s) for im in images]
            acc = accuracy(model, imgs, labels, device, args.batch_size)
            accs.append(acc)
            results.append([cond, name, unit, s, round(acc * 100, 2)])
        print(f"  {name:14s} " + "  ".join(f"{s}: %{a * 100:.1f}" for s, a in zip(levels, accs)))

    with open(out_dir / "robustness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "corruption", "unit", "severity", "accuracy_pct"])
        w.writerows(results)

    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharey=True)
    for ax, (name, cond, fn, levels, unit) in zip(axes.ravel(), CORRUPTIONS):
        accs = [r[4] for r in results if r[1] == name]
        ax.plot(range(len(levels)), accs, "o-", color="#C44E52")
        for i, a in enumerate(accs):
            ax.text(i, a + 2, f"{a:.0f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(levels)), [str(s) for s in levels])
        ax.set_title(f"{cond}: {name}", fontsize=10)
        ax.set_xlabel(unit, fontsize=8)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test doğruluğu (%)")
    fig.suptitle(f"{args.model} - Kontrollü bozma testi: koşul ağırlaştıkça doğruluk "
                 f"(ilk nokta = bozulmamış test kümesi)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "robustness.png", dpi=150)
    plt.close(fig)

    # Örnek bozulmuş görseller (rapora koymak için)
    sample = images[0]
    fig, axes = plt.subplots(len(CORRUPTIONS), 5, figsize=(10, 2.1 * len(CORRUPTIONS)))
    for row, (name, cond, fn, levels, unit) in zip(axes, CORRUPTIONS):
        for ax, s in zip(row, levels):
            rng = np.random.default_rng(args.seed)
            im = fn(sample, s, rng) if fn in (noise, occlude) else fn(sample, s)
            ax.imshow(im)
            ax.set_title(f"{name} {s}", fontsize=7)
            ax.axis("off")
    fig.suptitle("Bozma testinde kullanılan işlemler ve şiddetleri", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))   # başlığa yer bırak
    fig.savefig(out_dir / "robustness_examples.png", dpi=110)
    plt.close(fig)
    print(f"B) Bozma testi: {out_dir / 'robustness.png'}")


if __name__ == "__main__":
    main()
