"""
Adım 2 - Model eğitimi
======================
Seçilen CNN'i transfer learning ile bayraklara uyarlar.

İki aşamalı eğitim:
  1) Isınma: Gövde dondurulur, yalnızca yeni sınıflandırma katmanı eğitilir.
     Yeni katman rastgele başladığı için ilk adımlardaki büyük hatalar,
     önceden öğrenilmiş gövde ağırlıklarını bozmasın diye.
  2) İnce ayar: Tüm model çözülür ve düşük öğrenme oranıyla eğitilir.
     Böylece gövdedeki özellikler de bayraklara uyum sağlar.

Aşırı öğrenmeye (overfitting) karşı:
  - Veri artırma (data.py)
  - Dropout (modelin sınıflandırıcısında)
  - Label smoothing: Model "%100 eminim" demek yerine biraz pay bırakmayı öğrenir
  - Weight decay: Ağırlıkların aşırı büyümesini cezalandırır
  - Erken durdurma: Doğrulama kaybı belli bir süre iyileşmezse eğitim durur

Ablasyon (aşırı öğrenme deneyi):
  --no-reg bayrağı veri artırmayı, dropout'u, label smoothing'i ve weight decay'i
  kapatır; sonuçlar --run-name ile ayrı klasöre yazılır (ör. mobilenet_v3_noreg).
  Bu çalıştırma yalnızca eğitim/doğrulama eğrilerini karşılaştırmak içindir;
  test kümesinde değerlendirilmez.

Test kümesi burada HİÇ kullanılmaz. Model seçimi doğrulama (val) kümesiyle yapılır;
test kümesi en sonda evaluate.py ile bir kez kullanılır.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\train.py --model mobilenet_v3
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Ekran açmadan dosyaya çizim
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import IMG_SIZE, MEAN, STD, load_split
from models import MODELS, PROJECT, build_model, set_backbone_trainable


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mobilenet_v3", choices=list(MODELS))
    p.add_argument("--epochs-head", type=int, default=5, help="1. aşama epoch sayısı")
    p.add_argument("--epochs-finetune", type=int, default=25, help="2. aşama en fazla epoch")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5, help="erken durdurma sabrı")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-reg", action="store_true",
                   help="ablasyon: veri artırma, dropout, label smoothing ve weight decay kapalı")
    p.add_argument("--run-name", default=None,
                   help="çıktı klasör adı (varsayılan: model adı)")
    return p.parse_args()


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """
    Bir epoch boyunca tüm veriyi bir kez dolaşır.
    optimizer verilirse eğitim yapar, verilmezse sadece ölçer (doğrulama).
    Ortalama kayıp ve doğruluk döndürür.
    """
    training = optimizer is not None
    model.train(training)  # Dropout ve BatchNorm eğitim/değerlendirme modunda farklı davranır
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)            # ileri geçiş: her sınıf için bir skor (logit)
            loss = loss_fn(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()                # geri yayılım: gradyanları hesapla
                optimizer.step()               # ağırlıkları güncelle
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


def plot_history(history, path, model_name):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, title in [(axes[0], "loss", "Kayıp (loss)"), (axes[1], "acc", "Doğruluk (accuracy)")]:
        ax.plot(epochs, [h[f"train_{key}"] for h in history], "o-", label="Eğitim")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], "o-", label="Doğrulama")
        ax.set_title(f"{model_name} - {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
        # 1. ve 2. aşamayı ayıran dikey çizgi
        n_head = sum(1 for h in history if h["stage"] == "head")
        ax.axvline(n_head + 0.5, color="gray", linestyle="--", label="İnce ayar başlangıcı")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Model: {args.model}")

    # ------------------------------------------------------------- Veri
    train_ds = load_split("train", train=not args.no_reg)
    val_ds = load_split("val")
    class_names = train_ds.classes
    assert class_names == val_ds.classes, "train ve val klasörlerindeki ülkeler farklı!"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, persistent_workers=True)
    print(f"Eğitim: {len(train_ds)} görsel | Doğrulama: {len(val_ds)} görsel | Sınıf: {len(class_names)}")

    # ------------------------------------------------------------ Model
    model = build_model(args.model, num_classes=len(class_names)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parametre sayısı: {n_params / 1e6:.2f} M")
    if args.no_reg:
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        print("ABLASYON: veri artırma, dropout, label smoothing ve weight decay kapalı")

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.0 if args.no_reg else 0.1)

    run_name = args.run_name or args.model
    model_dir = PROJECT / "models" / run_name
    result_dir = PROJECT / "results" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    best_path = model_dir / "best.pt"

    history = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    epoch = 0
    start_time = time.time()

    stages = [
        # (aşama adı, epoch sayısı, öğrenme oranı, gövde eğitilsin mi)
        ("head", args.epochs_head, args.lr_head, False),
        ("finetune", args.epochs_finetune, args.lr_finetune, True),
    ]
    for stage, n_epochs, lr, backbone_trainable in stages:
        set_backbone_trainable(model, backbone_trainable)
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"\n=== Aşama: {stage} | eğitilen parametre: "
              f"{sum(p.numel() for p in trainable) / 1e6:.2f} M | lr={lr} ===")
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0 if args.no_reg else 0.01)
        # Kosinüs zamanlayıcı: öğrenme oranını aşama boyunca yavaşça sıfıra yaklaştırır
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

        for _ in range(n_epochs):
            epoch += 1
            t0 = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
            current_lr = scheduler.get_last_lr()[0]
            scheduler.step()

            history.append(dict(epoch=epoch, stage=stage, lr=current_lr,
                                train_loss=train_loss, train_acc=train_acc,
                                val_loss=val_loss, val_acc=val_acc,
                                seconds=round(time.time() - t0, 1)))
            improved = val_loss < best_val_loss
            print(f"Epoch {epoch:2d} [{stage:8s}] "
                  f"train loss {train_loss:.3f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f} | "
                  f"{time.time() - t0:.0f} sn {'*' if improved else ''}")

            # En iyi modeli (en düşük doğrulama kaybı) kaydet
            if improved:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save({
                    "model_name": args.model,
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": IMG_SIZE, "mean": MEAN, "std": STD,
                    "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc,
                }, best_path)
            else:
                epochs_without_improvement += 1

            # Erken durdurma yalnızca ince ayar aşamasında
            if stage == "finetune" and epochs_without_improvement >= args.patience:
                print(f"Erken durdurma: {args.patience} epoch boyunca doğrulama kaybı iyileşmedi.")
                break

    total_minutes = (time.time() - start_time) / 60

    # ------------------------------------------------------ Kayıtlar
    with open(result_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    plot_history(history, result_dir / "training_curves.png", run_name)

    best = torch.load(best_path, weights_only=False)
    summary = {
        "model": args.model,
        "parameters_million": round(n_params / 1e6, 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "epochs_run": epoch,
        "best_epoch": best["epoch"],
        "best_val_loss": round(best["val_loss"], 4),
        "best_val_acc": round(best["val_acc"], 4),
        "training_minutes": round(total_minutes, 1),
        "hyperparameters": vars(args),
    }
    with open(result_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nBitti: {total_minutes:.1f} dk | En iyi epoch {best['epoch']} | "
          f"val acc {best['val_acc']:.3f} | Model: {best_path.relative_to(PROJECT)}")


if __name__ == "__main__":  # Windows'ta DataLoader çok işlemli çalışırken bu koruma şart
    main()
