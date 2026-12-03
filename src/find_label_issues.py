"""
Adım 1b - Şüpheli etiketleri bulma (çapraz doğrulama)
=====================================================
Veri setinde yanlış etiketli görseller var (ör. "Irak" klasöründe Kürdistan bayrağı,
"Çekya" klasöründe bölge bayraklarından oluşan bir kolaj).

Bunları TEST sonuçlarına bakarak bulmak yanlış olur: o zaman test kümesi dolaylı olarak
eğitime karışır. Bunun yerine yalnızca train + val görsellerini kullanıyoruz:

  1) train + val görsellerini 5 eşit parçaya (fold) böl.
  2) Her seferinde 4 parçayla kısa bir model eğit, kalan 1 parçayı tahmin ettir.
     Böylece her görsel, onu HİÇ görmemiş bir model tarafından tahmin edilmiş olur
     ("out-of-fold" tahmin).
  3) Modelin kendi etiketine çok düşük olasılık verdiği görseller "şüpheli" sayılır.
     Bunlar yanlış etiketli olabilir, ya da sadece zor görsellerdir.
  4) Şüpheliler bir insan tarafından gözle kontrol edilir; karar insanındır.

Test kümesi bu betikte hiç kullanılmaz. Test kümesi ayrıca, model kullanmadan,
aynı kurala göre baştan sona gözle incelenir (review_sheets.py).

Üretilen dosyalar (results/label_issues/):
  oof_predictions.csv   Her train/val görseli için out-of-fold tahmin
  suspects.csv          Şüpheli görseller (en şüpheliler üstte)
  suspects_XX.png       Gözle kontrol için şüpheli görsel sayfaları

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\find_label_issues.py
"""

import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

from data import load_split
from models import PROJECT, build_model, set_backbone_trainable
from train import run_epoch

OUT = PROJECT / "results" / "label_issues"
N_FOLDS = 5
SEED = 42
# Kısa eğitim: amaç en iyi modeli değil, "bu görsel etiketine benziyor mu?" sorusuna
# makul bir cevap veren bir modeli elde etmek.
EPOCHS_HEAD, EPOCHS_FINETUNE = 2, 6
# Model verilen etikete bu olasılıktan daha az veriyorsa görsel şüphelidir
SUSPECT_PROB = 0.10


def make_folds(labels, n_folds, seed):
    """Katmanlı bölme: her ülkenin görselleri parçalara eşit dağıtılır."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(labels), dtype=int)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % n_folds
    return fold_of


def train_fold(train_set, device, n_classes):
    model = build_model("mobilenet_v3", n_classes).to(device)
    # persistent_workers kapalı: her parçada yeni DataLoader açılıyor; açık kalırsa önceki
    # parçaların işçi süreçleri kapanmaz ve RAM dolar (7,7 GB'lık bilgisayarda çöktü).
    loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for backbone, epochs, lr in [(False, EPOCHS_HEAD, 1e-3), (True, EPOCHS_FINETUNE, 1e-4)]:
        set_backbone_trainable(model, backbone)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            run_epoch(model, loader, loss_fn, device, opt)
            sched.step()
    return model


@torch.no_grad()
def predict(model, dataset, device):
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    model.eval()
    return torch.cat([torch.softmax(model(x.to(device)), 1).cpu() for x, _ in loader]).numpy()


def save_sheets(rows, names, prefix, per_sheet=24, cols=6):
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        r = (len(chunk) + cols - 1) // cols
        fig, axes = plt.subplots(r, cols, figsize=(cols * 2.6, r * 3.1))
        for ax in np.array(axes).ravel():
            ax.axis("off")
        for k, (ax, row) in enumerate(zip(np.array(axes).ravel(), chunk)):
            ax.imshow(Image.open(row["path"]).convert("RGB"))
            ax.set_title(f"#{s + k + 1} Etiket: {row['label']}\nModel: {row['pred']} "
                         f"(%{float(row['pred_prob']) * 100:.0f})", fontsize=7.5)
        fig.tight_layout()
        fig.savefig(OUT / f"{prefix}_{s // per_sheet + 1:02d}.png", dpi=110)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda")

    # Aynı görseller, iki farklı ön işlemeyle: eğitim için artırmalı, tahmin için artırmasız
    aug = ConcatDataset([load_split("train", train=True), load_split("val", train=True)])
    plain_parts = [load_split("train"), load_split("val")]
    plain = ConcatDataset(plain_parts)
    names = plain_parts[0].classes
    samples = plain_parts[0].samples + plain_parts[1].samples
    labels = np.array([y for _, y in samples])
    print(f"train+val: {len(samples)} görsel, {len(names)} sınıf, {N_FOLDS} parça")

    fold_of = make_folds(labels, N_FOLDS, SEED)
    oof = np.zeros((len(samples), len(names)), dtype=np.float32)
    for f in range(N_FOLDS):
        t0 = time.time()
        train_idx = np.where(fold_of != f)[0]
        hold_idx = np.where(fold_of == f)[0]
        model = train_fold(Subset(aug, train_idx), device, len(names))
        oof[hold_idx] = predict(model, Subset(plain, hold_idx), device)
        acc = (oof[hold_idx].argmax(1) == labels[hold_idx]).mean()
        print(f"Parça {f + 1}/{N_FOLDS}: doğruluk {acc:.3f} | {time.time() - t0:.0f} sn")

    pred = oof.argmax(1)
    given_prob = oof[np.arange(len(labels)), labels]
    print(f"Out-of-fold doğruluk: {(pred == labels).mean():.4f}")

    rows = []
    for i, (path, y) in enumerate(samples):
        rows.append({"path": path, "split": "train" if i < len(plain_parts[0]) else "val",
                     "label": names[y], "pred": names[pred[i]],
                     "label_prob": round(float(given_prob[i]), 4),
                     "pred_prob": round(float(oof[i, pred[i]]), 4)})
    with open(OUT / "oof_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    suspects = sorted([r for r in rows if r["label_prob"] < SUSPECT_PROB], key=lambda r: r["label_prob"])
    with open(OUT / "suspects.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["no"] + list(rows[0].keys()))
        w.writeheader()
        for k, r in enumerate(suspects, 1):
            w.writerow({"no": k, **r})
    save_sheets(suspects, names, "suspects")
    print(f"Şüpheli görsel: {len(suspects)} (etiket olasılığı < {SUSPECT_PROB})")


if __name__ == "__main__":
    main()
