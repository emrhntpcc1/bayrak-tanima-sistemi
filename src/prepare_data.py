"""
Adım 1 - Veri hazırlama
=======================
Kaggle "Country Flags" veri setinden seçtiğimiz 72 ülkeyi alır,
kopya görselleri temizler ve veriyi train / val / test olarak yeniden böler.

Neden Kaggle'ın hazır train/test ayrımını kullanmıyoruz?
  Veri setinde aynı görselin birden fazla kopyası var ve bazı kopyalar
  hem train'de hem test'te bulunuyor. Bu "veri sızıntısı" (data leakage)
  demek: model test görselini eğitimde zaten görmüş olur ve skor
  olduğundan yüksek çıkar. Bu yüzden önce kopyaları siliyor, sonra
  kendimiz bölüyoruz.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\prepare_data.py
"""

import csv
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------- Ayarlar
PROJECT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT / "data" / "raw" / "flags"   # Kaggle'dan gelen train/ ve test/
OUT_DIR = PROJECT / "data" / "processed"       # Bizim yeni train/ val/ test/

SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42            # Aynı tohum = her çalıştırmada aynı bölme (tekrarlanabilirlik)
NEAR_DUP_BITS = 4    # İki görselin şekil parmak izi en fazla bu kadar bit farklıysa...
NEAR_DUP_COLOR = 6   # ...VE ortalama renk farkı (0-255 ölçeğinde) bundan küçükse kopya sayılır

# Klasör adları veri setindeki İngilizce adlarla birebir aynı olmalı.
COUNTRIES = [
    # Avrupa (26)
    "Turkey", "Germany", "France", "Italy", "Spain", "United Kingdom",
    "Netherlands", "Belgium", "Switzerland", "Austria", "Portugal", "Greece",
    "Poland", "Sweden", "Norway", "Finland", "Denmark", "Ireland", "Ukraine",
    "Russia", "Croatia", "Czechia", "Romania", "Hungary", "Albania", "Serbia",
    # Asya (23)
    "China", "Japan", "South Korea", "India", "Pakistan", "Indonesia",
    "Thailand", "Vietnam", "Philippines", "Malaysia", "Saudi Arabia", "Iran",
    "Israel", "Kazakhstan", "Azerbaijan", "Mongolia", "Nepal", "Qatar",
    "Lebanon", "Georgia", "Bangladesh", "Sri Lanka", "Iraq",
    # Amerika (11)
    "United States", "Canada", "Mexico", "Brazil", "Argentina", "Colombia",
    "Chile", "Peru", "Cuba", "Jamaica", "Panama",
    # Afrika (10)
    "Egypt", "South Africa", "Nigeria", "Kenya", "Morocco", "Algeria",
    "Ethiopia", "Ghana", "Tanzania", "Uganda",
    # Okyanusya (2)
    "Australia", "Papua New Guinea",
]


# ------------------------------------------------------- Yardımcı fonksiyonlar
def file_md5(path):
    """Dosyanın baytlarından özet çıkarır. Birebir aynı dosyalar aynı özeti verir."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(path, size=8):
    """
    "Fark hash'i" (difference hash): görselin kaba bir parmak izi.
    1) Görseli 9x8 piksele küçült ve griye çevir.
    2) Her satırda yan yana iki pikseli karşılaştır: sol > sağ ise 1, değilse 0.
    Sonuç 64 bitlik bir sayı. Yeniden kaydedilmiş veya hafif farklı
    sıkıştırılmış kopyalar birebir aynı dosya olmasa da neredeyse aynı
    parmak izini verir.
    """
    img = Image.open(path).convert("L").resize((size + 1, size))
    px = img.tobytes()  # her piksel 1 bayt (0-255 gri değer)
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a, b):
    """İki parmak izi arasında kaç bit farklı."""
    return bin(a ^ b).count("1")


def color_thumb(path, size=8):
    """
    Görselin 8x8 renkli küçük hali. dHash gri tonlamada çalıştığı için
    renk tonunu göremez: örneğin İrlanda bayrağının farklı tonlardaki
    iki çizimini kopya sanar. Bu küçük renkli görselle renkleri de karşılaştırıyoruz.
    """
    return Image.open(path).convert("RGB").resize((size, size)).tobytes()


def color_diff(a, b):
    """İki küçük renkli görsel arasındaki ortalama piksel farkı (0-255)."""
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def is_near_duplicate(fp_a, fp_b):
    """Şekil (dHash) VE renk neredeyse aynıysa iki görsel kopyadır."""
    return (hamming(fp_a[0], fp_b[0]) <= NEAR_DUP_BITS and
            color_diff(fp_a[1], fp_b[1]) <= NEAR_DUP_COLOR)


# ------------------------------------------------------------------ Ana akış
def main():
    missing = [c for c in COUNTRIES if not (RAW_DIR / "train" / c).is_dir()]
    if missing:
        raise SystemExit(f"Veri setinde bulunamayan ülkeler: {missing}")

    # 1) Seçtiğimiz ülkelerin tüm görsellerini topla (Kaggle train + test birlikte)
    images = {c: sorted((RAW_DIR / "train" / c).glob("*.png")) +
                 sorted((RAW_DIR / "test" / c).glob("*.png"))
              for c in COUNTRIES}

    # 2) Farklı ülkeler altında birebir aynı dosya var mı? (etiket çelişkisi)
    #    Böyle bir görselin doğru etiketi belli değil, tüm kopyalarını atıyoruz.
    md5_owners = defaultdict(set)
    md5_of = {}
    for c, paths in images.items():
        for p in paths:
            md5_of[p] = file_md5(p)
            md5_owners[md5_of[p]].add(c)
    conflicting = {h for h, owners in md5_owners.items() if len(owners) > 1}

    # 3) Her ülke içinde kopyaları ve neredeyse-kopyaları ele
    kept = {}
    stats = []  # sunum için ülke bazında sayılar
    removed_examples = []  # (silinen, eşi) çiftleri - kontrol için
    for c, paths in images.items():
        seen_md5 = {}
        kept_prints = []  # ((dhash, renkli küçük görsel), path)
        keep, n_exact, n_near, n_conflict = [], 0, 0, 0
        for p in paths:
            h = md5_of[p]
            if h in conflicting:
                n_conflict += 1
                continue
            if h in seen_md5:
                n_exact += 1
                continue
            fp = (dhash(p), color_thumb(p))
            twin = next((q for fq, q in kept_prints if is_near_duplicate(fp, fq)), None)
            if twin is not None:
                n_near += 1
                removed_examples.append((p, twin))
                continue
            seen_md5[h] = p
            kept_prints.append((fp, p))
            keep.append(p)
        kept[c] = keep
        stats.append([c, len(paths), n_exact, n_near, n_conflict, len(keep)])

    # 4) Her ülkeyi kendi içinde karıştırıp 70/15/15 böl (katmanlı bölme)
    #    Böylece her ülke her kümede aynı oranda temsil edilir.
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    rng = random.Random(SEED)
    split_counts = defaultdict(lambda: defaultdict(int))
    for c, paths in kept.items():
        paths = paths[:]
        rng.shuffle(paths)
        n = len(paths)
        n_train = round(n * SPLIT["train"])
        n_val = round(n * SPLIT["val"])
        parts = {"train": paths[:n_train],
                 "val": paths[n_train:n_train + n_val],
                 "test": paths[n_train + n_val:]}
        for split, items in parts.items():
            dest = OUT_DIR / split / c
            dest.mkdir(parents=True, exist_ok=True)
            for p in items:
                # Kaggle train ve test'inde aynı dosya adı olabilir; kaynağı ada ekliyoruz
                shutil.copy2(p, dest / f"{p.parent.parent.name}_{p.name}")
            split_counts[c][split] = len(items)

    # 5) Sunumda kullanmak için özet tablo
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "original", "exact_dup", "near_dup",
                    "label_conflict", "kept", "train", "val", "test"])
        for row in stats:
            sc = split_counts[row[0]]
            w.writerow(row + [sc["train"], sc["val"], sc["test"]])

    with open(OUT_DIR / "removed_near_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["removed", "kept_twin"])
        for p, q in removed_examples:
            w.writerow([p.relative_to(RAW_DIR).as_posix(), q.relative_to(RAW_DIR).as_posix()])

    tot = [sum(r[i] for r in stats) for i in range(1, 6)]
    print(f"Ülke sayısı          : {len(COUNTRIES)}")
    print(f"Toplam görsel        : {tot[0]}")
    print(f"Birebir kopya        : {tot[1]}")
    print(f"Neredeyse kopya      : {tot[2]}")
    print(f"Etiket çelişkisi     : {tot[3]}")
    print(f"Kalan                : {tot[4]}")
    for s in SPLIT:
        print(f"  {s:5s}: {sum(split_counts[c][s] for c in COUNTRIES)}")
    print(f"En az görselli ülkeler: {sorted(stats, key=lambda r: r[5])[:5]}")


if __name__ == "__main__":
    main()
