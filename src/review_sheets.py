"""
Gözle kontrol sayfaları
=======================
Bir kümedeki (varsayılan: test) tüm görselleri ülke ülke, numaralı küçük resimler
halinde sayfalara dizer. Model KULLANILMAZ; amaç her görseli aynı kurala göre
gözle kontrol etmektir:

  KURAL - Şunlar "hatalı etiket" sayılır ve veri setinden çıkarılır:
    1) Başka bir ülkenin / bölgenin bayrağı (ör. Irak klasöründe Kürdistan bayrağı)
    2) Ulusal bayrak olmayan görsel (kolaj, harita, bölge bayrakları, logo)
    3) Bayrağın tarihi / kraliyet / armalı farklı bir versiyonu (ör. eski Mısır bayrağı)
  Bulanık, uzak, eğik veya dalgalı ama DOĞRU bayrak gösteren görseller kalır;
  bunlar hata değil, modelin öğrenmesi gereken zor örneklerdir.

Görsel numarası, o ülke klasöründeki dosyaların alfabetik sırasıdır.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\review_sheets.py --split test
    .venv\\Scripts\\python src\\review_sheets.py --split train --countries Georgia Iraq
      (--countries verilirse her ülke kendi sayfasında, satırlara sarılarak gösterilir)
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from data import DATA_DIR
from models import PROJECT

COUNTRIES_PER_SHEET = 4
THUMB = 96


def country_sheet(split, country, out, cols=10):
    """Tek bir ülkenin tüm görselleri, satırlara sarılmış numaralı ızgara."""
    files = sorted((DATA_DIR / split / country).glob("*.png"))
    rows = (len(files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.4))
    for ax in axes.ravel():
        ax.axis("off")
    for k, (ax, f) in enumerate(zip(axes.ravel(), files)):
        img = Image.open(f).convert("RGB")
        img.thumbnail((THUMB, THUMB))
        ax.imshow(img)
        ax.set_title(str(k + 1), fontsize=7)
    fig.suptitle(f"{split} / {country} ({len(files)} görsel)", fontsize=10)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"{split}_{country.replace(' ', '_')}.png", dpi=100)
    plt.close(fig)


def trainval_sheets(out, per_sheet=3, cols=14):
    """
    Her ülkenin train ve val görsellerini birlikte gösterir (t1, t2 ... / v1, v2 ...).
    Sayfa başına per_sheet ülke; her ülke kendi satır bloğunda.
    """
    countries = sorted(d.name for d in (DATA_DIR / "train").iterdir() if d.is_dir())
    for s in range(0, len(countries), per_sheet):
        group = countries[s:s + per_sheet]
        items = {c: [("t", f) for f in sorted((DATA_DIR / "train" / c).glob("*.png"))] +
                    [("v", f) for f in sorted((DATA_DIR / "val" / c).glob("*.png"))] for c in group}
        n_rows = sum((len(v) + cols - 1) // cols for v in items.values())
        fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 1.0, n_rows * 1.1))
        for ax in axes.ravel():
            ax.axis("off")
        row = 0
        for c in group:
            counters = {"t": 0, "v": 0}
            for k, (sp, f) in enumerate(items[c]):
                counters[sp] += 1
                ax = axes[row + k // cols][k % cols]
                img = Image.open(f).convert("RGB")
                img.thumbnail((72, 72))
                ax.imshow(img)
                label = f"{sp}{counters[sp]}"
                ax.set_title(f"{c[:12]} {label}" if k == 0 else label, fontsize=6,
                             color="black" if sp == "t" else "blue")
            row += (len(items[c]) + cols - 1) // cols
        fig.tight_layout(pad=0.2)
        fig.savefig(out / f"trainval_review_{s // per_sheet + 1:02d}.png", dpi=90)
        plt.close(fig)
    print(f"{len(countries)} ülke, {(len(countries) + per_sheet - 1) // per_sheet} sayfa -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test", "trainval"])
    p.add_argument("--countries", nargs="*", help="Yalnızca bu ülkeler, her biri ayrı sayfada")
    args = p.parse_args()
    split = args.split

    out = PROJECT / "results" / "label_issues"
    out.mkdir(parents=True, exist_ok=True)
    if split == "trainval":
        trainval_sheets(out)
        return
    if args.countries:
        for c in args.countries:
            country_sheet(split, c, out)
        print(f"{len(args.countries)} ülke sayfası -> {out}")
        return
    countries = sorted(d.name for d in (DATA_DIR / split).iterdir() if d.is_dir())
    max_n = max(len(list((DATA_DIR / split / c).glob("*.png"))) for c in countries)

    for s in range(0, len(countries), COUNTRIES_PER_SHEET):
        group = countries[s:s + COUNTRIES_PER_SHEET]
        fig, axes = plt.subplots(len(group), max_n, figsize=(max_n * 1.25, len(group) * 1.5))
        for row, country in enumerate(group):
            files = sorted((DATA_DIR / split / country).glob("*.png"))
            for col in range(max_n):
                ax = axes[row][col]
                ax.axis("off")
                if col < len(files):
                    img = Image.open(files[col]).convert("RGB")
                    img.thumbnail((THUMB, THUMB))
                    ax.imshow(img)
                    ax.set_title(f"{country[:14]} {col + 1}" if col == 0 else str(col + 1), fontsize=7)
        fig.tight_layout(pad=0.3)
        fig.savefig(out / f"{split}_review_{s // COUNTRIES_PER_SHEET + 1:02d}.png", dpi=100)
        plt.close(fig)
    print(f"{len(countries)} ülke, {(len(countries) + COUNTRIES_PER_SHEET - 1) // COUNTRIES_PER_SHEET} sayfa -> {out}")


if __name__ == "__main__":
    main()
