# ROC eğrileri

Değerlendirme formu Soru 3'te "ROC/PR eğrisi" ister. PR eğrileri `evaluate.py` ile
(`results/<model>/precision_recall.png`), ROC eğrileri `src/roc_curves.py` ile üretildi.

| Dosya | İçerik |
|---|---|
| `results/roc_comparison.png` | Üç CNN'in micro-average ROC karşılaştırması (doğrusal ve log FPR) |
| `results/<model>/roc.png` | Model başına micro ve macro-average ROC |
| `results/<model>/roc_auc.json` | AUC değerleri ve en düşük AUC'li sınıflar |

**Test kümesi ilkesi:** ROC için modeller yeniden eğitilmedi veya ayarlanmadı. `evaluate.py`'nin
kullandığı aynı `best.pt` ağırlıkları test kümesinde yeniden çalıştırıldı ve doğruluğun
`test_metrics.json` ile birebir aynı çıktığı betik içinde kontrol edildi.

**Çok sınıflı ROC nasıl çizildi?** 72 sınıflı problemde ROC "bir sınıf ve geri kalanlar"
(one-vs-rest) mantığıyla hesaplanır:

- **Micro-average:** 691 × 72 (görüntü, sınıf) çiftinin her biri ayrı bir evet/hayır
  sorusu sayılır ve tek bir eğri çizilir.
- **Macro-average:** Her ülke için ayrı ROC çizilir, sonra ortalaması alınır. Her ülkeye
  eşit ağırlık verir.

## Sonuçlar (test, 691 görüntü)

| Model | Micro AUC | Macro AUC | AUC = 1 olan sınıf | En düşük AUC'li sınıflar |
|---|---:|---:|---:|---|
| MobileNetV3 | 0,99991 | 0,99992 | 66 / 72 | Kanada 0,9964 · İsviçre 0,9987 · Arnavutluk 0,9996 |
| EfficientNet-B0 | 0,99997 | 0,99997 | 66 / 72 | Tayland 0,9993 · Şili 0,9995 · Kanada 0,9997 |
| DenseNet121 | 0,99997 | 0,99998 | 69 / 72 | Tayland 0,9991 · Arnavutluk 0,9996 · Pakistan 0,9999 |
| HOG + SVM (temel) | — | — | — | Olasılık çıktısı kaydedilmediği için çizilmedi |

## Yorum

- AUC değerleri 1'e çok yakındır. Doğrusal eksende eğriler sol üst köşeye yapışık
  göründüğü için ikinci grafikte FPR ekseni log ölçeğe, TPR ekseni 0,9–1 aralığına
  yakınlaştırıldı. Modeller arasındaki fark ancak bu bölgede görünür.
- **Düşük FPR bölgesinde** (FPR ≈ 10⁻⁴, yani her 10 000 yanlış sınıf skorundan yalnızca biri
  eşiği geçerken) DenseNet121 doğru sınıfların ~%99'unu, MobileNetV3 ise ~%97–98'ini yakalar.
  Bu sıralama, doğruluk tablosundaki sıralamayla aynıdır.
- **AUC'nin bu kadar yüksek olması, modelin hiç hata yapmadığı anlamına gelmez.** 72 sınıfta
  her görüntü için 71 "negatif" skor vardır ve bunların neredeyse hepsi sıfıra yakındır.
  Bu da FPR'yi yapay olarak küçültür. Sınıf sayısı fazla ve dengesiz (1 pozitif, 71 negatif)
  olduğu için **PR eğrisi ve macro F1 bu problemde daha bilgilendiricidir**. Bu yüzden
  ana ölçüt olarak doğruluk ve macro F1 kullanıldı; ROC ek bilgi olarak sunuldu.
- En düşük AUC'li sınıflar hata analizindeki karışıklıklarla örtüşür. Örneğin Kanada ile
  İsviçre (kırmızı-beyaz, ortada tek sembol) MobileNetV3'te birbirine karıştırılmıştır
  (bkz. `results/mobilenet_v3/hata_analizi.md`).
