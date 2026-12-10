# Görüntü ön işleme: yapılan adımlar ve gerekçeleri

Bu belge değerlendirme formundaki Soru 1'in "görüntü ön işleme" ölçütünü karşılar. Bu ölçüt
yeniden boyutlandırma, renk uzayı, normalizasyon, histogram işlemleri ve filtrelemenin
gerekçeleriyle açıklanmasını ister. Kullanılan **ve bilerek kullanılmayan** her adımın nedeni
aşağıda verilmiştir. Sayılar `results/veri_analizi/summary.json` ve
`results/mobilenet_v3/robustness.csv` dosyalarından alınmıştır.

Ön işleme tek bir yerde tanımlıdır (`src/data.py`). Uygulamalarda birebir aynısı kullanılır:
Streamlit'te `app/onnx_predictor.py`, telefonda `mobile/www/js/preprocess.js`. Parametreler
model dosyasının yanındaki `model_info.json` içinde saklanır.

## Özet akış

```
Görüntü (herhangi boyut/format)
  → EXIF yönünü düzelt                       (yalnızca uygulamada: telefon fotoğrafları)
  → RGB'ye çevir                             (RGBA / gri / CMYK → 3 kanal)
  → 224 × 224'e yeniden boyutlandır (bilinear)
  → [yalnızca eğitimde: veri artırma]
  → 0–255 → 0–1 ölçekle
  → ImageNet ortalaması/std'si ile normalize et
  → tensör (1, 3, 224, 224)
```

## 1. Yeniden boyutlandırma: 300×300 → 224×224, bilinear

- **Neden 224?** Kullanılan üç CNN (MobileNetV3, EfficientNet-B0, DenseNet121) ImageNet'te
  224×224 girdiyle önceden eğitilmiştir. Aynı boyut kullanılınca önceden öğrenilmiş
  filtrelerin ölçeği (bir kenarın kaç piksel tuttuğu) korunur. Ayrıca son evrişim
  katmanında 7×7'lik bir özellik haritası oluşur; Grad-CAM haritaları bu çözünürlüktedir.
- **Neden kırpmadan doğrudan küçültme?** Veri setindeki bütün görüntüler zaten kare
  (300×300) olduğu için yeniden boyutlandırma en-boy oranını değiştirmez. ImageNet'teki
  standart "kenarı 256'ya getir, ortadan 224 kırp" yöntemi kullanılmadı, çünkü bayrağın
  kenarındaki ayırt edici öğeleri (ör. Çekya'nın üçgeni, Nepal'in sivri ucu, Finlandiya
  haçının sol kolu) kesebilirdi.
- **Neden bilinear?** Küçültmede yumuşak ve hızlı bir enterpolasyondur. Pillow büyük bir
  görüntüyü küçültürken filtreyi genişletir (antialias), bu yüzden fotoğraflarda
  merdivenlenme (aliasing) oluşmaz. Telefonda tarayıcının kendi küçültmesi farklı sonuç
  verdiği için Pillow'un algoritması JavaScript'te birebir yeniden yazıldı
  (`preprocess.js`). Böylece aynı fotoğraf her iki uygulamada da aynı olasılıkları verir.
- **Telefonda en-boy oranı:** Kamera ve kırpma çerçevesi 3:2 orandadır (bayrakların çoğunun
  oranı). Bu çerçeve 224×224'e küçültülünce bayrak yatayda sıkışır. Veri setindeki
  bayraklar da yayıncı tarafından 300×300 kareye getirilmiş olduğundan (bkz.
  `docs/veri_seti.md`, Bölüm 5), eğitim görüntüleri de aynı şekilde sıkışık görünür.
  Yani uygulamadaki girdi, eğitim dağılımıyla tutarlıdır.

## 2. Renk uzayı: RGB (3 kanal), dönüşüm yok

- Veri setinin tamamı zaten RGB'dir. Uygulamada kullanıcıdan gelebilecek RGBA (saydam PNG),
  gri veya CMYK görüntüler `convert("RGB")` ile 3 kanala çevrilir.
- **Gri tonlamaya çevrilmedi:** Bayraklarda renk, sınıfı belirleyen en önemli bilgidir.
  Gri tonda İtalya, İrlanda ve Meksika, ya da Endonezya, Monako ve Polonya (ters çevrilmiş)
  neredeyse ayırt edilemez.
- **HSV/Lab'a çevrilmedi:** Önceden eğitilmiş ağırlıklar RGB girdi bekler. Başka bir renk
  uzayı bu ağırlıkların faydasını büyük ölçüde yok ederdi. Renk uzayı bilgisi yalnızca iki
  yerde ayrıca kullanıldı: HOG+SVM temel yönteminde HSV renk histogramı öznitelik olarak,
  veri kalitesi analizinde ise doygunluk ölçüsü olarak.
- **EXIF yönü:** Telefon fotoğrafları piksel olarak yan kaydedilip yönü EXIF etiketinde
  tutulabilir. Uygulamada `ImageOps.exif_transpose` (Streamlit) ve `createImageBitmap`
  (telefon) ile görüntü önce dik konuma getirilir. Veri setinde EXIF olmadığı için
  eğitimde bu adıma gerek yoktur.

## 3. Normalizasyon: ImageNet ortalaması ve standart sapması

`piksel = (piksel / 255 − ortalama) / std`, ortalama = (0,485, 0,456, 0,406) ve
std = (0,229, 0,224, 0,225).

Kendi veri setimizin kanal istatistikleri (`summary.json`, train kümesi) şöyledir:

| | R | G | B |
|---|---:|---:|---:|
| Bayrak veri seti ortalaması | 0,572 | 0,483 | 0,484 |
| ImageNet ortalaması | 0,485 | 0,456 | 0,406 |
| Bayrak veri seti std | 0,369 | 0,358 | 0,371 |
| ImageNet std | 0,229 | 0,224 | 0,225 |

Bayrak görüntüleri ImageNet'e göre **daha kırmızı** (bayrakların çoğunda kırmızı var) ve
**daha kontrastlıdır** (düz, doygun renk alanları ve beyaz arka planlar). Buna rağmen
**ImageNet değerleri kullanıldı**, çünkü:

1. Önceden eğitilmiş ağırlıklar bu ölçekte normalize edilmiş girdiyle öğrenilmiştir. İlk
   katman filtrelerinin ve BatchNorm istatistiklerinin beklediği girdi budur.
2. İnce ayar aşamasında BatchNorm katmanları da eğitildiği için ağ, kalan küçük dağılım
   farkına kendiliğinden uyum sağlar.
3. Uygulamaların ve gelecekteki modellerin standart değerlerle çalışması daha az hata riski
   taşır. Değerler `model_info.json` dosyasına yazıldığı için telefon tarafı da aynısını kullanır.

Kendi veri istatistiklerimizle normalize etmek, ince ayar sonrasında belirgin bir fark
yaratmayacak bir değişiklik olduğu için denenmedi. Bu bir sınırlılık olarak belirtilebilir.

## 4. Histogram işlemleri: bilerek kullanılmadı

Histogram eşitleme veya CLAHE **uygulanmadı**. Gerekçeleri:

- **Rengi bozar.** Histogram eşitleme her kanalı ayrı ayrı gerdiğinde renk tonları değişir:
  kırmızı turuncuya, koyu mavi açık maviye kayabilir. Bayraklarda tam da bu ayrımlar sınıfı
  belirler. Örnekler: Türkiye ile Tunus'un kırmızısı, Hollanda ile Lüksemburg'un mavisi,
  İrlanda ile Fildişi Sahili'nin sırası.
- **Düz bayraklarda gürültüyü büyütür.** Fas veya Japonya gibi tek renk alanı büyük olan
  bayraklarda histogram çok dardır. Eşitleme bu dar aralığı 0–255'e gererek sıkıştırma
  bloklarını ve kumaş dokusunu ön plana çıkarır.
- **Sadece parlaklık kanalına uygulamak (Lab'ın L kanalında CLAHE) da gerekmedi.** Veri
  setinde karanlık görüntü oranı %2,1, aşırı pozlanmış görüntü oranı %5,3'tür. Model
  ışık değişimlerine zaten dayanıklıdır. Kontrollü bozma testinde (MobileNetV3, test kümesi)
  sonuçlar şöyledir:

  | Parlaklık çarpanı | 1,0 | 0,5 | 0,2 (çok karanlık) | 2,0 | 2,5 (çok parlak) |
  |---|---:|---:|---:|---:|---:|
  | Doğruluk | %98,4 | %98,6 | %98,4 | %97,3 | %96,2 |

- Işık dayanıklılığı histogram işlemiyle sabitlemek yerine **eğitim sırasında öğretildi**:
  `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0)`. Ton (hue) kaydırması
  0'dır, çünkü rengin kendisi sınıf bilgisidir.

## 5. Filtreleme: gürültü giderme bilerek kullanılmadı

Gauss, medyan veya bilateral filtre ile gürültü giderme **uygulanmadı**. Gerekçeleri:

- **Gürültü düşük.** Immerkær yöntemiyle tahmin edilen gürültü std'si medyanda 0,59 gri
  seviyedir. Yalnızca 12 görüntüde (%0,3) 5'in üzerindedir. Bunlarda da "gürültü" aslında
  duvar/deri dokusudur (`low_quality_examples.png`).
- **İnce ayrıntıları siler.** Brezilya'daki yazı, İspanya ve Portekiz'deki armalar,
  Meksika'daki kartal, Sri Lanka'daki aslan gibi ayrımlar küçük ayrıntılara dayanır.
  Grad-CAM haritaları modelin bu tür ayırt edici öğelere baktığını gösteriyor: İspanya'da
  arma, Arjantin'de güneş, Uganda'da turna (`results/mobilenet_v3/gradcam_correct.png`).
- **Model zaten dayanıklı.** Bozma testinde Gauss gürültüsü std = 25 iken doğruluk %97,7,
  std = 40 iken %95,8'dir.
- Bulanıklık ve gürültüye karşı dayanıklılık yine **veri artırma** ile sağlandı:
  `RandomApply([GaussianBlur(kernel_size=5)], p=0.2)`.

## 6. Veri artırma: yalnızca eğitim kümesinde

`src/data.py` → `train_transform`. Doğrulama, test ve uygulama `eval_transform` kullanır,
bu dönüşümde rastgelelik yoktur. `load_split(split, train=True)` yalnızca train kümesi için
çağrılır.

| Dönüşüm | Ayar | Taklit ettiği gerçek durum |
|---|---|---|
| `RandomResizedCrop` | ölçek 0,6–1,0, oran 0,75–1,33 | Bayrağın bir kısmı / farklı uzaklık |
| `RandomPerspective` | bozulma 0,3, p = 0,5 | Eğik açıdan çekim |
| `RandomRotation` | ±15° | Telefonu yamuk tutma, rüzgârda eğilen bayrak |
| `ColorJitter` | parlaklık/kontrast ±0,3, doygunluk ±0,2, **ton 0** | Gölge, güneş, gece |
| `GaussianBlur` | çekirdek 5, p = 0,2 | Odak kayması, hareket bulanıklığı |

**Bilerek kullanılmayan artırmalar:**

- **Yatay çevirme:** Bayrağın yönünü değiştirir. Örneğin İrlanda (yeşil-beyaz-turuncu)
  çevrilince Fildişi Sahili (turuncu-beyaz-yeşil) olur. Çekya'nın üçgeni sağa geçer.
- **Dikey çevirme:** Endonezya (kırmızı-beyaz) çevrilince Polonya (beyaz-kırmızı) olur.
- **Ton kaydırma:** Renk sınıfı belirlediği için kullanılmadı (bkz. Bölüm 4).

## 7. Eğitim, doğrulama ve uygulama arasındaki tutarlılık

- `export.py`, ONNX modelini dışa aktardıktan sonra aynı görüntülerde PyTorch ve ONNX
  çıktılarını karşılaştırır (`results/<model>/export_check.json`).
- `model_info.json`, girdi boyutunu, enterpolasyonu, renk sırasını, ölçeği, ortalamayı,
  std'yi ve sınıf sırasını içerir. Hem Streamlit hem telefon uygulaması ön işleme
  parametrelerini bu dosyadan okur. Böylece eğitim ve kullanım arasında ön işleme
  uyuşmazlığı (training–serving skew) oluşmaz.
