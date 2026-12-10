"""
Adım 2b - Aşırı öğrenme analizi (eğitim/doğrulama eğrileri)
===========================================================
İki karşılaştırma çizer:

  1) Ablasyon: aynı MobileNetV3, aynı veri, aynı tohum ve epoch sayısı
       - mobilenet_v3        : veri artırma + dropout + label smoothing + weight decay
       - mobilenet_v3_noreg  : hepsi kapalı (train.py --no-reg)
     Fark yalnızca düzenlileştirme tekniklerinden kaynaklanır.

  2) Üç CNN'in eğitim–doğrulama farkı (genelleme açığı) epoch'lara göre.

Not: Label smoothing kayıp değerinin alt sınırını yükseltir (doğru sınıfa en fazla
0,9 + 0,1/72 olasılık hedeflenir). Bu yüzden iki koşulun kayıp değerleri doğrudan
karşılaştırılmaz; her koşulun KENDİ eğitim ve doğrulama kaybı arasındaki fark ile
doğruluk farkı karşılaştırılır.

Yalnızca train/val kullanılır; test kümesine dokunulmaz.

Üretilen dosyalar (results/asiri_ogrenme/):
  ablation_curves.png   Düzenlileştirmeli vs düzenlileştirmesiz eğriler
  gap_by_model.png      Üç CNN'in genelleme açığı
  summary.csv           Son ve en iyi epoch değerleri

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\overfitting_plot.py
"""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import PROJECT

OUT = PROJECT / "results" / "asiri_ogrenme"
RUNS = {
    "mobilenet_v3": "Düzenlileştirme AÇIK",
    "mobilenet_v3_noreg": "Düzenlileştirme KAPALI",
}
MODELS = ["mobilenet_v3", "efficientnet_b0", "densenet121"]


def load(run):
    rows = list(csv.DictReader(open(PROJECT / "results" / run / "history.csv", encoding="utf-8")))
    h = {k: np.array([float(r[k]) for r in rows]) for k in
         ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]}
    h["n_head"] = sum(1 for r in rows if r["stage"] == "head")
    h["summary"] = json.loads((PROJECT / "results" / run / "train_summary.json").read_text(encoding="utf-8"))
    return h


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {r: load(r) for r in RUNS}

    # ---------------------------------------------------------- 1) Ablasyon
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for row, (run, label) in enumerate(RUNS.items()):
        h = runs[run]
        s = h["summary"]
        for col, (key, title) in enumerate([("loss", "Kayıp"), ("acc", "Doğruluk")]):
            ax = axes[row, col]
            ax.plot(h["epoch"], h[f"train_{key}"], "o-", ms=3, label="Eğitim")
            ax.plot(h["epoch"], h[f"val_{key}"], "o-", ms=3, label="Doğrulama")
            ax.axvline(h["n_head"] + 0.5, color="gray", ls="--", lw=1, label="İnce ayar başlangıcı")
            ax.axvline(s["best_epoch"], color="green", ls=":", lw=1.5,
                       label=f"En iyi epoch ({s['best_epoch']})")
            if key == "acc":
                ax.set_ylim(0.6, 1.01)
            ax.set_title(f"{label} – {title}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        ax = axes[row, 2]
        ax.plot(h["epoch"], h["val_loss"] - h["train_loss"], "o-", ms=3, color="C3",
                label="Kayıp farkı (doğr. − eğitim)")
        ax.plot(h["epoch"], h["train_acc"] - h["val_acc"], "s-", ms=3, color="C4",
                label="Doğruluk farkı (eğitim − doğr.)")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(h["n_head"] + 0.5, color="gray", ls="--", lw=1)
        ax.set_title(f"{label} – Genelleme açığı")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Fark")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MobileNetV3 ablasyonu: veri artırma + dropout + label smoothing + weight decay "
                 "açık / kapalı (aynı veri, aynı tohum)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "ablation_curves.png", dpi=140)
    plt.close(fig)

    # ---------------------------------------------- 2) Modellerin açığı
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in MODELS:
        h = load(m)
        axes[0].plot(h["epoch"], h["val_loss"] - h["train_loss"], "o-", ms=3, label=m)
        axes[1].plot(h["epoch"], h["train_acc"] - h["val_acc"], "o-", ms=3, label=m)
    for ax, t in zip(axes, ["Kayıp farkı (doğrulama − eğitim)", "Doğruluk farkı (eğitim − doğrulama)"]):
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(5.5, color="gray", ls="--", lw=1, label="İnce ayar başlangıcı")
        ax.set_title(t)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Fark")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Üç CNN'in genelleme açığı (düzenlileştirme açık)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "gap_by_model.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------ Özet
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "epochs_run", "best_epoch", "best_val_loss", "best_val_acc",
                    "last_train_loss", "last_val_loss", "last_train_acc", "last_val_acc",
                    "last_loss_gap", "last_acc_gap", "min_val_loss_epoch", "val_loss_rise_after_min"])
        for run in list(RUNS) + MODELS[1:]:
            h = load(run)
            s = h["summary"]
            i_min = int(np.argmin(h["val_loss"]))
            w.writerow([run, s["epochs_run"], s["best_epoch"], s["best_val_loss"], s["best_val_acc"],
                        round(h["train_loss"][-1], 4), round(h["val_loss"][-1], 4),
                        round(h["train_acc"][-1], 4), round(h["val_acc"][-1], 4),
                        round(h["val_loss"][-1] - h["train_loss"][-1], 4),
                        round(h["train_acc"][-1] - h["val_acc"][-1], 4),
                        int(h["epoch"][i_min]), round(h["val_loss"][-1] - h["val_loss"][i_min], 4)])
    print(open(OUT / "summary.csv", encoding="utf-8").read())


if __name__ == "__main__":
    main()
