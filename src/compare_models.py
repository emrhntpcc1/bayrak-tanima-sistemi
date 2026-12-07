"""
Adım 5 - Modelleri karşılaştırma
================================
Eğitilmiş tüm modellerin sonuçlarını tek bir tabloda toplar. Model eğitmez;
yalnızca train.py, evaluate.py ve export.py'nin her model için yazdığı
dosyaları okur:

  results/<model>/train_summary.json   parametre sayısı, eğitim süresi, en iyi epoch
  results/<model>/test_metrics.json    test kümesi sonuçları (evaluate.py)
  results/<model>/export_check.json    ONNX boyutu ve CPU tahmin süresi (export.py)

Tabloya yalnızca eğitilmiş yöntemler girer (results/<model>/train_summary.json olanlar).
Hiç eğitilmemiş modeller (ör. models.py'de tanımlı olup kullanılmayan densenet121)
tabloda görünmez; eğitilip değerlendirilmemiş modeller ise eksik sütunlarla görünür.

Üretilen dosyalar (results/):
  model_comparison.csv   Tablo (Excel ile açılabilir)
  model_comparison.md    Tablo (rapora kopyalanabilir Markdown)

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\compare_models.py
"""

import csv
import json

from models import MODELS, PROJECT

RESULTS = PROJECT / "results"

# (sütun başlığı, dosya, alan adı, biçim)
COLUMNS = [
    ("Doğruluk", "test_metrics", "accuracy", "pct"),
    ("Macro F1", "test_metrics", "macro_f1", "f3"),
    ("Top-5 doğruluk", "test_metrics", "top5_accuracy", "pct"),
    ("Hata (test)", "test_metrics", "errors", "int"),
    ("Parametre (M)", "train_summary", "parameters_million", "f2"),
    ("ONNX boyutu (MB)", "export_check", "onnx_size_mb", "f1"),
    ("CPU süresi (ms/görsel)", "export_check", "onnx_cpu_ms_per_image_with_preprocessing", "f1"),
    ("GPU süresi (ms/görsel)", "test_metrics", "inference_ms_per_image_gpu", "f1"),
    ("Eğitim süresi (dk)", "train_summary", "training_minutes", "f1"),
    ("En iyi epoch", "train_summary", "best_epoch", "int"),
]


def fmt(value, kind):
    if value is None:
        return "—"
    if kind == "pct":
        return f"%{value * 100:.2f}"
    if kind == "int":
        return str(int(value))
    return f"{value:.{kind[1]}f}"


def read_json(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_model_results(name):
    folder = RESULTS / name
    files = {key: read_json(folder / f"{key}.json")
             for key in ("train_summary", "test_metrics", "export_check")}
    classical = (files["train_summary"] or {}).get("method") == "classical"
    if files["train_summary"] is None:
        status = "henüz eğitilmedi"
    elif classical and files["test_metrics"] is not None:
        status = "tamam (klasik yöntem, ONNX yok)"
    elif files["test_metrics"] is None:
        status = "eğitildi, test edilmedi (evaluate.py)"
    elif files["export_check"] is None:
        status = "test edildi, dışa aktarılmadı (export.py)"
    else:
        status = "tamam"
    values = [(files[src] or {}).get(field) for _, src, field, _ in COLUMNS]
    # Klasik yöntemde ONNX yok: CPU süresi baseline_classic.py'nin kendi ölçümünden gelir
    cpu_col = [c[0] for c in COLUMNS].index("CPU süresi (ms/görsel)")
    if values[cpu_col] is None and files["test_metrics"]:
        values[cpu_col] = files["test_metrics"].get("inference_ms_per_image_cpu")
    return status, values


def main():
    # MODELS'teki modeller + results/ altında sonucu olan başka modeller
    # Yalnızca eğitilmiş yöntemler: MODELS sırasıyla CNN'ler, ardından diğerleri (ör. hog_svm)
    trained = {p.name for p in RESULTS.iterdir() if (p / "train_summary.json").exists()}
    names = [m for m in MODELS if m in trained] + sorted(trained - set(MODELS))

    rows = []
    for name in names:
        status, values = load_model_results(name)
        rows.append((name, status, values))

    # Tabloyu doğruluğa göre sırala (sonucu olmayanlar en sonda)
    rows.sort(key=lambda r: -(r[2][0] if r[2][0] is not None else -1))

    header = ["Model"] + [c[0] for c in COLUMNS] + ["Durum"]
    table = [[name] + [fmt(v, c[3]) for v, c in zip(values, COLUMNS)] + [status]
             for name, status, values in rows]

    # CSV: ham sayılar (Excel'de hesap yapılabilsin)
    with open(RESULTS / "model_comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        for name, status, values in rows:
            w.writerow([name] + ["" if v is None else v for v in values] + [status])

    # Markdown: rapora doğrudan kopyalanabilir
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in table]
    note = ("\nTüm yöntemler aynı eğitim/doğrulama/test bölümünü (seed=42) kullanır. CNN'ler "
            "aynı ön işleme/veri artırma ayarlarıyla eğitilmiştir; hog_svm klasik temel yöntemdir "
            "(HOG + HSV renk histogramı + RBF SVM, veri artırma yok). Test kümesi her yöntem için "
            "yalnızca bir kez, eğitim bittikten sonra kullanılmıştır. CPU süresi CNN'lerde ONNX "
            "Runtime ile, hog_svm'de öznitelik çıkarımı dahil scikit-learn ile ölçülmüştür.\n")
    # Batch boyutu farklı olan modelleri not düş (4 GB GPU belleğine sığdırmak için düşürülenler)
    batches = {}
    for name, _, _ in rows:
        hp = (read_json(RESULTS / name / "train_summary.json") or {}).get("hyperparameters", {})
        if "batch_size" in hp:
            batches.setdefault(hp["batch_size"], []).append(name)
    if len(batches) > 1:
        note += ("\nBatch boyutu: "
                 + "; ".join(f"{b} ({', '.join(n)})" for b, n in sorted(batches.items(), reverse=True))
                 + ". Küçük batch, model 4 GB GPU belleğine sığmadığı için kullanılmıştır; "
                   "diğer tüm hiperparametreler aynıdır.\n")
    (RESULTS / "model_comparison.md").write_text("\n".join(md) + "\n" + note, encoding="utf-8")

    # Konsol çıktısı
    widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
    for line in [header, ["-" * w for w in widths], *table]:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)))
    print(f"\nKaydedildi: {RESULTS / 'model_comparison.csv'}")
    print(f"Kaydedildi: {RESULTS / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
