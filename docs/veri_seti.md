# Veri seti: kaynak, etik uygunluk, özellikler ve kalite analizi

Bu belge değerlendirme formundaki Soru 1'in "veri setinin kaynağı ve tanıtılması" ve
"görüntü elde etme koşulları ve veri kalitesi" ölçütlerini karşılar.
Sayıların tamamı betiklerle üretilmiştir:

| Betik | Ürettiği |
|---|---|
| `src/prepare_data.py` | Ülke seçimi, kopya temizliği, train/val/test bölmesi → `data/processed/summary.csv` |
| `src/find_label_issues.py`, `src/review_sheets.py`, `src/remove_label_issues.py` | Hatalı etiket tespiti ve çıkarılması → `data/label_issues.csv` |
| `src/data_quality.py` | Çözünürlük, format, sınıf dağılımı ve kalite ölçüleri → `results/veri_analizi/` |

---

## 1. Kaynak

| Alan | Bilgi |
|---|---|
| Ad | **Country Flags** |
| Yayın yeri | Kaggle: <https://www.kaggle.com/datasets/jacobpatton/country-flags> |
| Yayınlayan | Kaggle kullanıcısı `jacobpatton` (görünen adı "RbCloud") |
| Tanım (sayfadaki) | "24,728 images of flags of 250 different countries." |
| Sürüm | Version 1 (1.83 GB), yaklaşık 4 yıl önce güncellenmiş |
| Klasör yapısı | `flags/train/<ülke>/` ve `flags/test/<ülke>/`, her birinde 249 ülke klasörü |
| İndirdiğimiz dosya sayısı | 24 870 görüntü (19 716 train + 5 154 test) |
| Lisans (sayfada yazan) | **"Unknown"** (belirtilmemiş) |
| Erişim tarihi | 10 Aralık 2026 |

Veri setinin sayfasında açıklama yoktur ("No description available"). Bu yüzden görüntülerin
nasıl toplandığı yayıncı tarafından belgelenmemiştir. Görüntülerin içeriğinden (filigranlar,
`facts.co` gibi site logoları, stok fotoğraf görünümü) **internetten toplanmış bayrak
görselleri** olduğu anlaşılmaktadır.

**Kaynakça biçimi (APA):**
jacobpatton. (t.y.). *Country Flags* [Veri seti]. Kaggle.
https://www.kaggle.com/datasets/jacobpatton/country-flags (Erişim: 10 Aralık 2026)

## 2. Etik ve hukuki uygunluk

- **Herkese açık veri:** Veri seti Kaggle'da herkese açık olarak yayınlanmıştır; indirmek
  için yalnızca ücretsiz bir Kaggle hesabı gerekir.
- **Lisans:** Yayıncı bir lisans seçmemiştir (Kaggle'da "Unknown"). Bu nedenle veri
  setini **yalnızca ticari olmayan, eğitim amaçlı bu ders projesinde** kullandık.
  Görüntüleri yeniden dağıtmıyoruz: `data/raw/` ve `data/processed/` klasörleri
  `.gitignore` ile GitHub deposunun dışında tutulmuştur. Depoda yalnızca dosya adları
  ve sayılar (`summary.csv`, `label_issues.csv`) vardır.
- **Konu:** Ulusal bayraklar her ülkenin resmî, kamuya açık sembolleridir; bayrak
  tasarımları kişisel veri içermez.
- **Kişisel veri:** Görüntülerin konusu bayraktır. Bazı fotoğraflarda arka planda insanlar
  veya binalar görünebilir, ancak hiçbir kimlik bilgisi etiketlenmemiş, saklanmamış veya
  kullanılmamıştır. Model yalnızca ülke sınıfını tahmin eder.
- **Hassasiyet:** Bayraklar siyasi semboller olduğu için veri temizliğinde **tarihi, kraliyet
  ve başka bölgelere ait bayrakları** (ör. komünist dönem Arnavutluk bayrağı) ayrı bir
  kural ile işaretleyip çıkardık (bkz. Bölüm 4). Böylece model bir ülkeyi güncel olmayan
  ya da başka bir topluluğa ait bir sembolle eşleştirmez.
- **Sınırlılık:** Görüntüler internetten toplandığı için bireysel görsellerin telif durumu
  bilinmemektedir. Proje ticari bir ürüne dönüştürülecek olsaydı lisansı belli bir veri
  setine (ör. Wikimedia Commons'tan CC lisanslı görüntüler) geçmek gerekirdi.

## 3. Görev ve etiket türü

- **Görev:** Tek etiketli, çok sınıflı **görüntü sınıflandırma**. Her görüntü tek bir ülkeye aittir.
- **Etiket türü:** Klasör adı = ülke adı (görüntü düzeyinde etiket). Sınırlayıcı kutu veya maske yoktur.
- **Sınıf sayısı:** Kaggle'daki 249 ülkeden **72'si** seçildi: Avrupa 26, Asya 23, Amerika 11,
  Afrika 10, Okyanusya 2. Liste `src/prepare_data.py` içindedir.

## 4. Ham veriden son veriye

| Aşama | Görüntü | Açıklama |
|---|---:|---|
| Seçilen 72 ülkenin ham görüntüleri | 7 241 | Kaggle train + test birleştirildi (ülke başına çoğunlukla 80 + 21) |
| Birebir kopyalar (MD5) | −157 | Aynı dosyanın tekrarları |
| Neredeyse kopyalar (dHash ≤ 4 bit **ve** renk farkı < 6) | −2 243 | Yeniden kaydedilmiş/sıkıştırılmış aynı görseller |
| Çelişkili etiket (aynı görsel iki ülkede) | −6 | Hangisinin doğru olduğu bilinemediği için ikisi de çıkarıldı |
| **Kopya temizliği sonrası** | **4 835** | |
| Gözle etiket kontrolü | −312 | Başka ülke/bölge bayrağı, tarihi/kraliyet versiyonu, kolaj, yanlış ülke |
| **Son veri seti** | **4 523** | train 3 158 · val 674 · test 691 |

Kaggle'ın kendi train/test ayrımı kullanılmadı, çünkü aynı görselin kopyaları iki tarafta da
bulunuyordu (veri sızıntısı). Ham verinin yaklaşık üçte biri kopyaydı; temizlik yapılmasaydı
test skoru olduğundan yüksek çıkacaktı.

## 5. Teknik özellikler

`results/veri_analizi/summary.json`, `resolution.png`

| Özellik | Değer |
|---|---|
| Dosya formatı | **PNG** (4 523 / 4 523) |
| Renk modu / kanal | **RGB, 3 kanal** (saydamlık (alfa) kanalı veya gri görüntü yok) |
| Çözünürlük | **300 × 300 piksel, hepsi aynı** (0,09 MP) |
| En-boy oranı | 1:1 (kare) |
| Dosya boyutu | medyan 91,5 KB (en az 1,7 KB, en çok 240,8 KB) |
| EXIF / kamera bilgisi | **Hiçbir görüntüde yok** |
| 224 pikselden küçük görüntü | 0 |

**Görüntü elde etme koşulları hakkında:** Görüntülerin tamamının 300×300 kare PNG olması ve
hiçbirinde EXIF bulunmaması, yayıncının görüntüleri **toplandıktan sonra ortak bir boyuta
getirdiğini** gösterir. Bu yüzden kamera modeli, sensör veya orijinal çözünürlük bilgisi
geri elde edilemez. Rastgele örneklere bakıldığında (`random_examples.png`) veri seti
karışıktır:

- **Dijital/çizim bayraklar:** Düz renkli, beyaz arka planlı veya ikon tarzı görseller
  (ör. Fas, Nijerya, Japonya örnekleri)
- **Gerçek fotoğraflar:** Direkte dalgalanan bayraklar, gökyüzü/bina arka planı, farklı ışık
  ve açılar (ör. Türkiye, Danimarka, Endonezya örnekleri)
- **Dokulu/efektli görseller:** Kumaş kıvrımı, duvar/beton dokusu, ışık efektleri

Orijinal görseller kare değilse yayıncının yeniden boyutlandırması bayrağın en-boy oranını
bozmuş olabilir. Bu, bazı görüntülerde bayrakların hafifçe basık görünmesinin olası nedenidir.

## 6. Sınıf dağılımı

`results/veri_analizi/class_distribution.png`, `class_distribution.csv`

- Ülke başına ortalama **62,8** görüntü; en az **Gürcistan (34)**, en çok **Lübnan (87)**.
- En çok / en az oranı **2,56**. Bu orta düzeyde bir dengesizliktir. Sınıf ağırlıklı kayıp
  kullanılmadı. Bunun yerine sonuçlar **macro F1** ile de raporlandı; bu ölçüt her sınıfa
  eşit ağırlık verir.
- Her ülke kendi içinde %70/15/15 bölündü (katmanlı bölme), böylece her ülke üç kümede de
  aynı oranda temsil edilir.

## 7. Veri kalitesi analizi

`results/veri_analizi/quality_hist.png`, `low_quality_examples.png`, `image_stats.csv`

Her görüntü modelin gördüğü boyuta (224×224) küçültülüp altı ölçüyle incelendi:

| Ölçü | Yöntem | Medyan | Eşik | Eşiği aşan |
|---|---|---:|---|---:|
| Keskinlik | Laplacian varyansı | 330 | < 100 → bulanık | 439 (%9,7) |
| Parlaklık | Ortalama gri seviye | 126 | < 50 → karanlık | 93 (%2,1) |
| | | | > 205 → aşırı pozlama | 239 (%5,3) |
| Kontrast | Gri seviye std | 66 | < 25 → düşük | 124 (%2,7) |
| Gürültü | Immerkær (1996) sigma tahmini | 0,59 | > 5 → gürültülü | 12 (%0,3) |
| Kırpılma | 0 veya 255'e yapışmış piksel oranı | %1 | > %20 | 1 437 (%31,8) |
| Renk doygunluğu | HSV S kanalı ortalaması | 137 | — | — |

Herhangi bir eşiği aşan görüntü sayısı 1 909'dur (%42). Oranlar train (%41,6), val (%43,0) ve
test (%44,1) kümelerinde birbirine yakındır, yani kalite sorunları kümelere eşit dağılmıştır.

**Önemli yorum: Ölçülerin hepsi gerçek bir kalite sorununa işaret etmez.**
Uç örneklere bakıldığında (`low_quality_examples.png`):

- **"Bulanık" görünen görüntülerin çoğu bulanık değildir.** Laplacian varyansı kenar
  miktarını ölçer. Fas, Bangladeş, Rusya, Almanya gibi **düz renkli, az kenarlı bayrakların
  dijital görselleri** bu ölçüde doğal olarak düşük çıkar. Bulanıklık için en çok işaretlenen
  ülkeler de bunlardır (Fas 34, Vietnam 31, Kolombiya 27, Rusya 27, Almanya 26).
  Gerçek odak bulanıklığı az sayıdadır.
- **"Kırpılma" büyük ölçüde beyaz arka planlı dijital görsellerden kaynaklanır** (ör. Papua
  Yeni Gine 49, Nepal 40, Finlandiya 38). Bu bir pozlama hatası değil, görüntü türünün
  (çizim/ikon) göstergesidir. Veri setinin yaklaşık üçte biri bu tarzdadır.
- **"Aşırı pozlama"** en çok beyaz zeminli bayraklarda görülür (Japonya 27, Güney Kore 17).
  Bu ülkelerde parlaklığın yüksek olması bayrağın kendi rengidir.
- **Gerçek karanlık görüntüler** vardır (93 adet). Bunlar çoğunlukla siyah arka planlı
  efektli görseller ve gece/karanlık fotoğraflardır (Papua Yeni Gine 16, Avustralya 7).
- **Gürültü** neredeyse hiç sorun değildir (medyan sigma 0,59). En gürültülü görüntüler
  duvar/deri dokusu üzerine basılmış bayraklardır; burada "gürültü" aslında dokudur.

**Sonuç ve alınan önlemler:**

1. Veri setinde gürültü düşük olduğu için **gürültü giderici filtre uygulanmadı**.
   Ayrıntılı gerekçe için bkz. `docs/on_isleme.md`.
2. Karanlık ve parlak görüntüler gerçek kullanım koşullarını (gece, güneş, beyaz arka plan)
   temsil ettiği için **veri setinden çıkarılmadı**. Model bu çeşitliliği öğrenmelidir.
3. Bunun yerine eğitimde veri artırma ile ışık (parlaklık/kontrast ±%30) ve bulanıklık
   (Gauss, p = 0,2) çeşitliliği artırıldı.
4. Kalite ölçülerinin model hatalarıyla ilişkisi `results/mobilenet_v3/hata_analizi.md`
   dosyasında incelendi: Çeyrek dilimlere göre hata oranları %0,6 ile %2,9 arasındadır ve
   belirgin bir eğilim yoktur. Kontrollü karartma testinde (parlaklık × 0,2) doğruluk
   %98,4'te kalmıştır.

**Veri kayması riski:** Veri setindeki görüntülerin önemli bir kısmı düzgün kadrajlanmış,
bayrağın görüntünün büyük kısmını kapladığı internet görselleridir. Telefon kamerasıyla
uzaktan, eğik açıdan veya kısmen kapalı çekilen bayraklar bu dağılımın dışında kalır.
Bozma testinde bayrak kadrajın %35'ine küçüldüğünde doğruluk %65,7'ye düşmektedir. Uygulamadaki
kamera çerçevesi ve kırpma aracı bu riski azaltmak için eklenmiştir.

## Kaynaklar

- jacobpatton. (t.y.). *Country Flags* [Veri seti]. Kaggle. https://www.kaggle.com/datasets/jacobpatton/country-flags
- Immerkær, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding, 64*(2), 300–302.
- Pech-Pacheco, J. L., Cristóbal, G., Chamorro-Martínez, J., & Fernández-Valdivia, J. (2000).
  Diatom autofocusing in brightfield microscopy: A comparative study. *Proceedings of the 15th
  International Conference on Pattern Recognition (ICPR)*, 3, 314–317. (Laplacian varyansı ile keskinlik ölçümü)
- Krawetz, N. (2013). *Kind of like that* [dHash algoritması]. The Hacker Factor Blog.
