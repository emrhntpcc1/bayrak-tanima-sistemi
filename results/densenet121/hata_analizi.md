# DenseNet121 – Hata analizi, Grad-CAM ve dayanıklılık

Model: `densenet121` (karşılaştırma için eğitildi; uygulamada MobileNetV3 kullanılıyor).
Test kümesi: 691 görsel, 72 ülke. Test doğruluğu %99.13, **6 hata** (MobileNetV3: %98.41, 11 hata).

Üretim: `src/explain.py` (Grad-CAM), `src/error_analysis.py` (koşul analizi ve bozma testi).
Grafikler bu klasörde: `gradcam_correct.png`, `gradcam_wrong.png`, `error_by_condition.png`,
`robustness.png`, `robustness_examples.png`.

## 1. Açıklanabilirlik: Grad-CAM

Grad-CAM, son evrişim bloğunun (1024 kanal, 7×7) çıktısı üzerinden hesaplandı. DenseNet'te
`model.features` BatchNorm ile biter ve son ReLU `forward()` içinde ayrıca uygulanır; Grad-CAM
haritaları bu ReLU'dan **sonraki** aktivasyonlarla çıkarılmıştır.

**Doğru tahminlerde** (`gradcam_correct.png`) model MobileNetV3'teki gibi bayrağın **ayırt edici
öğesine** bakıyor: Hırvatistan'da arma, Arjantin'de güneş, İsviçre'de haç, Cezayir'de hilal ve
yıldız, Gana'da yıldız, Azerbaycan'da hilal ve yıldız. Hollanda, Avusturya ve Endonezya gibi
düz şeritli bayraklarda renk geçişlerine bakıyor. Arka plan (gökyüzü, direk, çimen) soğuk
renkte kalıyor.

Nijerya örneğinde bayrak kadrajın tamamını kapladığı için harita tüm görsele yayılıyor; bu,
modelin üç dikey şeridin tamamını birlikte kullandığını gösteriyor.

## 2. Hatalı tahminlerin tek tek incelenmesi

| # | Gerçek → Tahmin | Güven | Gözlem (görüntü + Grad-CAM) | Neden kategorisi |
|---|---|---|---|---|
| 1 | Albania → United States | %28 | Görselde **iki bayrak** var: ABD ve Arnavutluk. MobileNetV3 de aynı hatayı yapmıştı; aslında yanlış sayılmaz | Çoklu bayrak / etiket belirsizliği |
| 2 | Algeria → Pakistan | %34 | **Alışılmadık varyant**: hilal beyaz ile yeşil şeridin sınırına taşmış. Pakistan haritası yeşil alana bakıyor, doğru sınıf Cezayir ise %31 ile ikinci sırada | Resmî olmayan varyant |
| 3 | Italy → Denmark | %30 | **İki küçük bayrak alt alta**, beyaz zeminde. Doğru sınıf %24 ile ikinci; İtalya haritası iki bayrağın kenarlarına bakıyor | Alışılmadık kompozisyon |
| 4 | Pakistan → Saudi Arabia | %41 | Bayrak **katlanmış ve gölgede**, beyaz şerit dar görünüyor. Koyu yeşil zemin ve beyaz hilal Suudi Arabistan'ın yeşil zemin + beyaz deseniyle karışmış | Katlanma + ışık |
| 5 | Spain → Germany | **%63** | **Çizim (ikon) tarzı** bayrak. Dalganın gölgeli bölümünde kırmızı koyulaşıp siyaha yaklaşıyor; Almanya haritası tam bu gölgeli bölgeye bakıyor (siyah-kırmızı-sarı) | Gölgelendirme / çizim tarzı |
| 6 | Thailand → Denmark | %15 | Bayrak **çok katlanmış**, ayırt edici orta mavi şerit kısmen görünüyor, kırmızı-beyaz öne çıkmış. MobileNetV3 bunu Avusturya'ya benzetmişti | Katlanma |

Arnavutluk, Pakistan ve Tayland hatalarında Grad-CAM haritası **boş** çıkıyor. Bu Grad-CAM'in
bilinen bir sınırlılığı: model hiçbir sınıfa güvenmediğinde (%1–%41) kanal ağırlıklı toplam her
yerde negatif olur ve ReLU sonrası harita sıfırlanır. Bu durumda haritadan yorum yapılamaz,
gözlemler görüntünün kendisine dayanıyor.

**Kategorilere göre özet:**

| Neden | Hata sayısı |
|---|---|
| Katlanma / ışık ile ayırt edici bölgenin gizlenmesi (Pakistan, Tayland) | 2 |
| Görselde birden fazla bayrak veya alışılmadık düzen (Arnavutluk, İtalya) | 2 |
| Resmî olmayan varyant veya çizim tarzı (Cezayir, İspanya) | 2 |

**MobileNetV3 ile karşılaştırma:** İki modelin ortak hataları Arnavutluk (iki bayrak),
Pakistan ve Tayland (katlanma) görselleri. MobileNetV3'ün Kanada → İsviçre (%94, karlı dağ
arka planı) hatasını DenseNet121 **yapmıyor**; MobileNetV3'teki arka plana dayanma riskinin bu
görselde DenseNet121'de görülmediği söylenebilir. Ancak tek bir görselden genel sonuç
çıkarılamaz.

**Güven ile ilişki:** 6 hatanın 5'inde güven %42'nin altında. Doğru tahminlerde ortalama güven
%91, hatalılarda %35. **0.50 güven eşiği** bu 5 hatayı yakalıyor; bedeli 685 doğru tahminin
yalnızca 5'inin (%0.7) uyarıya düşmesi (MobileNetV3'te 20, %2.9). **Eşiği geçen tek hata
İspanya → Almanya (%63).**

## 3. Test görsellerinin koşullarına göre hata oranı

`error_by_condition.png` / `error_by_condition.csv`: Görseller keskinlik, parlaklık, kontrast ve
renk doygunluğu ölçülerine göre dört eşit gruba ayrıldı. Gruplardaki hata sayısı 0 ile 4
arasında, genel hata oranı %0.9. Hata sayısı çok az olduğu için **hiçbir ölçüde anlamlı bir
eğilim yok**; koşulların etkisi bölüm 4'teki kontrollü testle ölçüldü.

## 4. Kontrollü bozma testi (ışık, açı, ölçek, bulanıklık, örtüşme)

`robustness.png` / `robustness.csv`: Bozulmamış test doğruluğu %99.1. Parantez içinde aynı
şiddette MobileNetV3'ün doğruluğu var.

| Koşul | Bozma | Hafif | Orta | Ağır | En ağır |
|---|---|---|---|---|---|
| Işık | Karartma (×0.7 → ×0.2) | %99.1 (98.4) | %99.1 (98.6) | %99.1 (98.8) | %98.8 (98.4) |
| Işık | Aşırı pozlama (×1.3 → ×2.5) | %98.8 (98.0) | %99.0 (97.7) | %98.4 (97.3) | %97.5 (96.2) |
| Açı | Döndürme (10° → 45°) | %99.0 (98.6) | %98.7 (97.8) | %97.5 (97.0) | %89.9 (93.9) |
| Açı | Perspektif (0.1 → 0.4) | %99.1 (98.6) | %98.4 (96.7) | %94.2 (88.1) | **%67.9** (50.8) |
| Ölçek | Kadrajdaki oran (0.7 → 0.25) | %98.4 (97.3) | %96.1 (90.3) | %86.8 (65.7) | **%66.9** (38.5) |
| Bulanıklık | Gauss σ (1 → 6 px) | %98.8 (98.6) | %98.7 (98.4) | %97.4 (95.2) | %90.9 (85.5) |
| Gürültü | Std (10 → 60) | %98.8 (98.3) | %98.7 (97.7) | %98.3 (95.8) | %98.3 (92.2) |
| Örtüşme | Kapatılan alan (%10 → %50) | %96.8 (97.5) | %87.8 (90.9) | %59.9 (68.5) | **%37.6** (47.2) |

**Yorum:**

- DenseNet121 **ölçek, perspektif, bulanıklık ve gürültüye** MobileNetV3'ten belirgin şekilde
  daha dayanıklı. En büyük fark küçük ölçekte: bayrak kadrajın %25'ini kapladığında %66.9'a
  karşı %38.5.
- **Örtüşmede ise daha zayıf** (%50 kapatmada %37.6'ya karşı %47.2) ve 45° döndürmede biraz
  daha kötü (%89.9'a karşı %93.9). DenseNet121 bayrağın daha geniş bir bölümünü birlikte
  kullanıyor olabilir; bu, bayrak küçülünce avantaj, büyük kısmı kapanınca dezavantaj oluyor.
- Zayıf noktalar MobileNetV3 ile aynı: **küçük ölçek, güçlü perspektif ve büyük örtüşme**.

## 5. Sonuç

DenseNet121, test kümesinde ve bozma testlerinin çoğunda MobileNetV3'ten daha iyi. Buna karşılık
CPU'da yaklaşık 4 kat yavaş (27.3 ms'ye karşı 6.3 ms) ve ONNX dosyası 28 MB (16.7 MB'a karşı).
Telefonda çevrimdışı çalışan uygulama için MobileNetV3 seçimi bu yüzden korunuyor; DenseNet121
sonuçları, daha büyük bir modelin doğruluk ve dayanıklılıkta ne kadar kazanç sağladığını
gösteren bir üst sınır olarak kullanılabilir.

MobileNetV3 raporundaki sınırlılıklar (kapalı küme, tek etiket varsayımı, veri kayması riski) bu
model için de aynen geçerlidir.
