# MobileNetV3 – Hata analizi, Grad-CAM ve sınırlılıklar

Model: `mobilenet_v3` (uygulamada kullanılan model). Test kümesi: 691 görsel, 72 ülke.
Test doğruluğu %98.41, **11 hata**.

Üretim: `src/explain.py` (Grad-CAM), `src/error_analysis.py` (koşul analizi ve bozma testi).
Grafikler bu klasörde: `gradcam_correct.png`, `gradcam_wrong.png`, `error_by_condition.png`,
`robustness.png`, `robustness_examples.png`.

## 1. Açıklanabilirlik: Grad-CAM

Grad-CAM, son evrişim katmanının (960 kanal, 7×7) tahmin edilen sınıfa göre gradyanlarını
kullanarak modelin kararında en etkili olan bölgeleri ısı haritası olarak gösterir.

**Doğru tahminlerde** (`gradcam_correct.png`) model bayrağın **ayırt edici öğesine** bakıyor:

- İspanya'da arma, Arjantin'de güneş, Uganda'da turna, Filipinler'de güneş ve üçgen
- Çekya'da üçgenin ucu, Finlandiya'da haç, Bangladeş'te kırmızı daire
- Hollanda'da şeritler arası geçiş, Tanzanya'da çapraz şerit
- Birden fazla bayrak olan görsellerde (İran) hepsine birden bakıyor

Arka plan (gökyüzü, direk, bina) genellikle soğuk renkte kalıyor. Bu, modelin çoğunlukla bayrağın
kendisine dayanarak karar verdiğini gösteriyor.

## 2. Hatalı tahminlerin tek tek incelenmesi

`gradcam_wrong.png` dosyasında her hata için iki harita var: modelin seçtiği sınıfın haritası ve
doğru sınıfın haritası.

| # | Gerçek → Tahmin | Güven | Gözlem (görüntü + Grad-CAM) | Neden kategorisi |
|---|---|---|---|---|
| 1 | Albania → United States | %41 | Görselde **iki bayrak** var: ABD ve Arnavutluk. Model ABD bayrağına bakmış, aslında yanlış sayılmaz | Çoklu bayrak / etiket belirsizliği |
| 2 | Brazil → Sweden | %22 | **Ters ışık**, bayrak karanlık ve katlanmış. Yeşil-sarı koyulaşınca mavi-sarıya benzemiş | Işık + katlanma |
| 3 | Canada → Switzerland | **%94** | Bayrak küçük, arkada **karlı dağlar** var. İsviçre haritası bayrakta yoğun, ama dağlara da hafifçe yayılıyor. Alp manzarası büyük olasılıkla kararı İsviçre'ye çekmiş | **Arka plan kısayolu (olası)** |
| 4 | Chile → Georgia | %32 | **Dört dalgalanan bayrak**, kırmızı-beyaz kısımlar öne çıkmış, mavi kanton küçük | Çoklu bayrak + dalgalanma |
| 5 | Colombia → Serbia | %19 | **Armalı (kartallı) varyant**. Sırbistan bayrağında da kartallı arma var | Resmî olmayan varyant |
| 6 | Norway → Greece | %34 | **İki küçük bayrak alt alta**, beyaz zemin ve filigran yazı var. Haç deseni Yunanistan'a çekmiş | Alışılmadık kompozisyon |
| 7 | Pakistan → Finland | %12 | Bayrak **küçük ve katlanmış**, beyaz şerit ile hilal kısmen görünüyor | Katlanma + küçük ölçek |
| 8 | Peru → Mexico | %33 | **Armalı devlet bayrağı**. Meksika'nın da ortada amblemi var, iki harita da ambleme bakıyor | Benzer amblem / varyant |
| 9 | Russia → Switzerland | %20 | Bayrak **kadrajda küçük**, bulutlu karmaşık gökyüzü var | Küçük ölçek + arka plan |
| 10 | Thailand → Austria | %20 | Bayrak **çok katlanmış**, ayırt edici orta mavi şerit görünmüyor, kırmızı-beyaz kalmış | Katlanma |
| 11 | Vietnam → Sri Lanka | %16 | Gerçek bayrak değil, **yazılı arma/yama** var. Sarı çerçeve Sri Lanka'nın sarı kenarını andırıyor | Alan dışı biçim (domain shift) |

**Kategorilere göre özet:**

| Neden | Hata sayısı |
|---|---|
| Katlanma / dalgalanma ile ayırt edici bölgenin gizlenmesi (Brezilya, Pakistan, Tayland) | 3 |
| Görselde birden fazla bayrak veya alışılmadık düzen (Arnavutluk, Şili, Norveç) | 3 |
| Armalı/resmî olmayan bayrak varyantı (Kolombiya, Peru) | 2 |
| Bayrağın kadrajda küçük kalması (Rusya) | 1 |
| Arka plana dayanma, olası (Kanada) | 1 |
| Bayrak dışı biçim: yama, yazı (Vietnam) | 1 |

**Güven ile ilişki:** 11 hatanın 10'unda modelin güveni %42'nin altında. Doğru tahminlerde
ortalama güven %86, hatalılarda %31.

Uygulamadaki **0.50 güven eşiği** bu 10 hatayı yakalıyor. Bu görsellerde kullanıcıya yanlış
ülke gösterilmiyor, "emin değilim" uyarısı veriliyor. Bunun bedeli, 680 doğru tahminin 20'sinin de
(%2.9) uyarıya düşmesi. **Eşiği geçen tek hata Kanada → İsviçre (%94).** En tehlikeli hata
türü bu: model hem yanılıyor hem de çok emin.

## 3. Test görsellerinin koşullarına göre hata oranı

`error_by_condition.png` / `error_by_condition.csv`: Görseller keskinlik, parlaklık, kontrast ve
renk doygunluğu ölçülerine göre dört eşit gruba ayrıldı.

- Gruplardaki hata sayıları 1 ile 5 arasında, genel hata oranı %1.6. Hata sayısı bu kadar az
  olduğu için **hiçbir ölçüde anlamlı bir eğilim yok**.
- En büyük fark kontrastta görülüyor. En düşük kontrastlı grupta hata oranı %2.9 (5/173), en
  yüksek kontrastlı grupta %0.6 (1/173). Bu fark tutarlı bir yön gösteriyor, ancak bu kadar az
  örnekle kesin sonuç çıkarılamaz.
- Bu yüzden koşulların etkisini ayrıca kontrollü bir testle ölçtük (bölüm 4).

## 4. Kontrollü bozma testi (ışık, açı, ölçek, bulanıklık, örtüşme)

`robustness.png` / `robustness.csv`: Bozulmamış test doğruluğu %98.4. Tüm test kümesi artan
şiddette bozulduğunda:

| Koşul | Bozma | Hafif | Orta | Ağır | En ağır |
|---|---|---|---|---|---|
| Işık | Karartma (×0.7 → ×0.2) | %98.4 | %98.6 | %98.8 | %98.4 |
| Işık | Aşırı pozlama (×1.3 → ×2.5) | %98.0 | %97.7 | %97.3 | %96.2 |
| Açı | Döndürme (10° → 45°) | %98.6 | %97.8 | %97.0 | %93.9 |
| Açı | Perspektif (0.1 → 0.4) | %98.6 | %96.7 | %88.1 | **%50.8** |
| Ölçek | Kadrajdaki oran (0.7 → 0.25) | %97.3 | %90.3 | %65.7 | **%38.5** |
| Bulanıklık | Gauss σ (1 → 6 px) | %98.6 | %98.4 | %95.2 | %85.5 |
| Gürültü | Std (10 → 60) | %98.3 | %97.7 | %95.8 | %92.2 |
| Örtüşme | Kapatılan alan (%10 → %50) | %97.5 | %90.9 | %68.5 | **%47.2** |

**Yorum:**

- **Işık değişimine dayanıklı.** Eğitimdeki parlaklık ve kontrast artırması işe yaramış. Ancak
  buradaki karartma tüm pikselleri aynı oranda koyulaştırıyor. Gerçek düşük ışıkta ayrıca sensör
  gürültüsü ve renk kayması olur, gerçek hayatta etki daha büyük olabilir.
- **Döndürme, gürültü ve hafif bulanıklık** sorun yaratmıyor.
- **Zayıf noktalar:**
  - **Küçük ölçek:** Bayrak kadrajın yarısından azını kapladığında doğruluk hızla düşüyor.
  - **Güçlü perspektif:** Bayrağın yandan görünmesi doğruluğu düşürüyor.
  - **Büyük örtüşme:** Bayrağın %20'den fazlası kapandığında doğruluk belirgin düşüyor.

  Bu sonuç, test kümesindeki gerçek hatalarla da uyumlu: küçük kalan Rusya, katlanarak kısmen
  gizlenen Tayland ve Pakistan bayrakları yanlış tahmin edilmişti.
- Uygulamadaki **kamera çerçevesi ve galeri kırpma aracı**, kullanıcıyı bayrağı kadrajı
  dolduracak şekilde çekmeye yönlendirerek tam olarak ölçek zayıflığını hafifletiyor.

## 5. Sınırlılıklar ve veri kayması riski

1. **Kapalı küme (72 ülke):** Model yalnızca eğitildiği 72 ülkeyi tanır. Listede olmayan bir
   bayrağı her zaman bu 72 ülkeden birine benzetir. Örneğin listede olmayan Monako'nun bayrağı,
   listedeki Endonezya bayrağıyla neredeyse aynıdır. Model bu bayrağı büyük olasılıkla yüksek
   güvenle Endonezya diye tahmin eder. Güven eşiği bu riski azaltıyor ama tamamen önlemiyor.
2. **Arka plana dayanma (kısayol öğrenme):** Kanada → İsviçre hatasında (%94 güven) Grad-CAM haritası bayrağın
   yanında karlı dağlara da uzanıyor; model büyük olasılıkla manzaradan etkilendi. Eğitim verisinde bazı ülkeler tipik manzaralarla birlikte görünüyorsa,
   model bayrak yerine manzarayı öğrenebilir. Bu hata güven eşiğiyle yakalanamıyor.
3. **Ölçek, perspektif ve örtüşme:** Bayrak küçük kaldığında, yandan görüldüğünde ya da büyük
   kısmı kapandığında doğruluk %38–51'e kadar düşüyor (bölüm 4).
4. **Varyantlar ve tek etiket varsayımı:** Armalı devlet bayrakları, yama, rozet ve yazılı
   versiyonlar ile birden fazla bayrak içeren görseller sorun çıkarıyor. Model her görsele tek
   ülke atıyor, ama gerçek fotoğraflarda yan yana birden fazla bayrak sık görülür.
5. **Veri kayması riski:** Veri seti internetten toplanmış ve çoğunlukla düzgün, iyi aydınlatılmış,
   bayrağın kadrajı doldurduğu görsellerden oluşuyor. Telefon kamerasıyla çekilen gerçek
   fotoğraflar farklı olacak:
   - uzaktan ve küçük bayraklar
   - gece veya ters ışık
   - hareket bulanıklığı
   - farklı kamera renk işleme

   Bu farklar test doğruluğunu (%98.4) gerçek kullanımda düşürebilir. Bölüm 4'teki bozma testi
   bu düşüşün hangi koşullarda büyüyeceğini gösteriyor.

**İyileştirme önerileri:**

- Ölçek ve perspektif artırmasının güçlendirilmesi: daha küçük `RandomResizedCrop` ölçeği,
  daha güçlü perspektif.
- Örtme artırması eklenmesi (`RandomErasing`).
- Telefonla çekilmiş gerçek fotoğraflardan küçük bir test kümesi toplanması.
- Listede olmayan ülkeler için ayrı bir "bilinmeyen" sınıfı ya da açık küme yöntemleri.
