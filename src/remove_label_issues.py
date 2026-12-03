"""
Adım 1c - Hatalı etiketli görselleri veri setinden çıkarma
===========================================================
data/label_issues.csv dosyasındaki görselleri (başka ülkenin/bölgenin bayrağı,
tarihi/kraliyet/armalı versiyon, kolaj vb.) data/processed içinden alır ve
data/removed_label_issues/<split>/<ülke>/ klasörüne TAŞIR. Silmek yerine taşıdığımız
için işlem geri alınabilir.

prepare_data.py veriyi baştan oluşturursa bu betik tekrar çalıştırılmalıdır.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\remove_label_issues.py
"""

import csv
import shutil

from data import DATA_DIR
from models import PROJECT

ISSUES = PROJECT / "data" / "label_issues.csv"
TRASH = PROJECT / "data" / "removed_label_issues"


def main():
    moved = missing = 0
    with open(ISSUES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = DATA_DIR / row["split"] / row["country"] / row["file"]
            if not src.exists():
                missing += 1
                continue
            dst = TRASH / row["split"] / row["country"] / row["file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved += 1
    print(f"Taşınan: {moved} | zaten yok: {missing} -> {TRASH}")
    for split in ["train", "val", "test"]:
        counts = {d.name: len(list(d.glob('*.png'))) for d in (DATA_DIR / split).iterdir() if d.is_dir()}
        print(f"{split}: {sum(counts.values())} görsel, en az {min(counts.values())} "
              f"({min(counts, key=counts.get)})")


if __name__ == "__main__":
    main()
