# Aşırı öğrenme ile mücadele

Bu belge değerlendirme formundaki Soru 2'nin "aşırı öğrenme ile mücadele" ölçütünü karşılar.
Bu ölçüt veri artırma, dropout, erken durdurma ve düzenlileştirme tekniklerinin **etkisinin
eğitim/doğrulama eğrileriyle tartışılmasını** ister. Etkiyi yalnızca anlatmak yerine bir
**ablasyon deneyi** ile ölçtük.

| Dosya | İçerik |
|---|---|
| `results/asiri_ogrenme/ablation_curves.png` | Düzenlileştirme açık / kapalı eğrileri |
| `results/asiri_ogrenme/gap_by_model.png` | Üç CNN'in genelleme açığı |
| `results/asiri_ogrenme/summary.csv` | Sayısal özet |
| `results/<model>/training_curves.png`, `history.csv` | Her modelin kendi eğrileri |

Üretim: `src/train.py --no-reg --run-name mobilenet_v3_noreg` ve `src/overfitting_plot.py`.
Bu analizde **yalnızca eğitim ve doğrulama kümeleri** kullanıldı; test kümesine dokunulmadı.

## 1. Kullanılan teknikler

| Teknik | Ayar | Nerede | Ne işe yarar |
|---|---|---|---|
| Transfer learning | ImageNet ağırlıkları | `models.py` | 3 158 eğitim görüntüsüyle sıfırdan eğitim yerine genel özellikler hazır gelir |
| İki aşamalı eğitim | 5 epoch yalnızca sınıflandırıcı, sonra tüm ağ | `train.py` | Rastgele başlayan yeni katmanın büyük gradyanları önceden eğitilmiş gövdeyi bozmaz |
| Veri artırma | kırpma, perspektif, döndürme, ışık, bulanıklık | `data.py` | Her epoch'ta aynı görüntünün farklı bir hâli → ezber zorlaşır |
| Dropout | p = 0,2 (sınıflandırıcıda) | `models.py` | Nöronların birbirine bağımlı ezber yapmasını engeller |
| Label smoothing | 0,1 | `train.py` | Hedef %100 değil ~%90 → model aşırı emin olmayı öğrenmez |
| Weight decay (AdamW) | 0,01 | `train.py` | Büyük ağırlıkları cezalandırır |
| Kosinüs öğrenme oranı | her aşamada sıfıra azalır | `train.py` | Sonda küçük, kararlı adımlar |
| Erken durdurma + en iyi model | sabır 5, en düşük **doğrulama kaybı** kaydedilir | `train.py` | Doğrulama kötüleşmeye başlarsa eğitim durur, en iyi epoch'un ağırlıkları kullanılır |

## 2. Ablasyon deneyi: düzenlileştirme açık ve kapalı

Aynı model (MobileNetV3-Large), aynı veri bölmesi, aynı tohum (42), aynı öğrenme oranları ve
aynı epoch üst sınırı kullanıldı. Tek fark: **veri artırma, dropout, label smoothing ve weight
decay'in dördü birden kapatıldı.** Transfer learning, iki aşamalı eğitim ve erken durdurma iki
koşulda da aynıdır.

| | Düzenlileştirme AÇIK | Düzenlileştirme KAPALI |
|---|---:|---:|
| Çalışan epoch | 30 / 30 | **23 / 30 (erken durdu)** |
| En iyi epoch (en düşük doğrulama kaybı) | 30 | 18 |
| **En iyi doğrulama doğruluğu** | **%99,11** | %97,03 |
| Son eğitim doğruluğu | %100 | %100 |
| Son doğrulama doğruluğu | %99,11 | %96,74 |
| **Doğruluk açığı (eğitim − doğrulama)** | **0,9 puan** | 3,3 puan |
| Son eğitim kaybı | 0,799 | **0,0004** |
| Kayıp açığı (doğrulama − eğitim) | 0,060 | 0,117 |
| En düşük noktadan sonra doğrulama kaybındaki artış | 0 (hâlâ düşüyordu) | +0,011 |
| Doğrulamada hata sayısı (674 görüntü) | 6 | 20 |

### Eğrilerin yorumu (`ablation_curves.png`)

**Düzenlileştirme kapalıyken klasik aşırı öğrenme görülür:**

- Eğitim kaybı 12. epoch'tan sonra neredeyse **sıfıra** iner (0,0004) ve eğitim doğruluğu
  %100'e oturur. Model eğitim görüntülerini ezberlemiştir.
- Doğrulama doğruluğu 12. epoch'ta %97,2 ile tepe yapar, sonra %96,7–97,0 arasında kalır.
  Eğitim verisindeki ilerleme artık doğrulamaya yansımaz.
- Doğrulama kaybı 18. epoch'ta en düşük değerine (0,106) iner, sonra **yükselmeye başlar**
  (0,122 → 0,117). Bu, aşırı öğrenmenin tipik işaretidir.
- **Erken durdurma devreye girer:** 5 epoch boyunca iyileşme olmayınca eğitim 23. epoch'ta
  durur ve 18. epoch'un ağırlıkları kullanılır.
- Isınma aşamasında bile (epoch 1–5) açık büyüktür: Eğitim doğruluğu %98,4'e çıkarken
  doğrulama %88,9'da kalır.

**Düzenlileştirme açıkken:**

- Eğitim ve doğrulama eğrileri birbirine çok yakın ilerler. İnce ayar boyunca doğruluk açığı
  1–3 puan civarında kalır, sonda 0,9 puana iner.
- Eğitim kaybı 0,80'in altına inmez. Bunun nedeni label smoothing'dir: Hedef dağılım
  %100 değil, doğru sınıfa ~%90 olduğu için kayıp sıfıra inemez. Bu nedenle iki koşulun
  **kayıp değerleri doğrudan karşılaştırılmamalı**; karşılaştırma her koşulun kendi
  eğitim–doğrulama farkı ve doğruluk üzerinden yapılmalıdır.
- Doğrulama kaybı 30 epoch boyunca **hiç yükselmedi**, sürekli (yavaşlayarak) düştü. Bu yüzden
  en iyi epoch son epoch'tur (30) ve erken durdurma tetiklenmedi. Bu bir sorun değil:
  Düzenlileştirme sayesinde model 30 epoch'ta henüz aşırı öğrenme noktasına ulaşmamıştır.
  Kosinüs zamanlayıcı da son epoch'larda öğrenme oranını sıfıra yaklaştırdığı için eğri
  yataylaşmıştır. Daha fazla epoch'un anlamlı bir kazanç sağlaması beklenmez.

**Sonuç:** Düzenlileştirme teknikleri doğrulama doğruluğunu **%97,0'dan %99,1'e** çıkardı.
Doğrulamadaki hata sayısı 20'den 6'ya, yani üçte birine indi. Genelleme açığı da 3,3 puandan
0,9 puana düştü.

**Sınırlılık:** Dört teknik birlikte kapatıldı. Bu deney toplam etkiyi gösterir, tekniklerin
**tek tek** katkısını ayırmaz. Her biri için ayrı eğitim yapmak (4 × ~7 dk) mümkündür, ancak
ders kapsamında toplam etkiyi göstermek yeterli görüldü. Ayrıca her koşul tek bir tohumla
eğitildi. Yine de 2 puanlık fark, modeller arasındaki farklardan (≈0,1–0,7 puan) çok daha
büyüktür.

## 3. Üç CNN'in genelleme açığı (`gap_by_model.png`)

Hepsi düzenlileştirme açık, aynı ayarlarla eğitildi:

| Model | En iyi epoch | En iyi doğrulama doğruluğu | Son doğruluk açığı | Son kayıp açığı | Doğrulama kaybı en düşük noktadan sonra yükseldi mi? |
|---|---:|---:|---:|---:|---|
| MobileNetV3 | 30 | %99,11 | 0,9 puan | 0,060 | Hayır |
| EfficientNet-B0 | 28 | %99,11 | 1,0 puan | 0,028 | Çok az (+0,002) |
| DenseNet121 | 29 | %99,41 | 0,6 puan | 0,007 | Çok az (+0,002) |

- Üç modelde de açık küçüktür ve ince ayar ilerledikçe kapanır. Belirgin bir aşırı öğrenme yoktur.
- En iyi epoch'lar 28–30 arasındadır, yani doğrulama kaybı eğitimin sonuna kadar iyileşmiştir.
  Erken durdurma hiçbirinde tetiklenmedi.
- DenseNet121'in kayıp açığı en küçüktür. Daha büyük model (7,0 M parametre) olmasına rağmen
  aynı düzenlileştirme ile daha iyi genelleşmiştir.
- İlk epoch'larda (1–2) doğrulama kaybının eğitim kaybından düşük olması normaldir:
  Eğitim kaybı epoch boyunca ortalanır ve modelin en kötü olduğu ilk adımları da içerir.
  Ayrıca eğitimde veri artırma ve dropout açıkken doğrulamada kapalıdır, bu yüzden doğrulama
  görüntüleri modele daha "kolay" gelir.

## 4. Test kümesiyle tutarlılık

Doğrulama ile test sonuçları birbirine yakındır. MobileNetV3'te doğrulama doğruluğu %99,1,
test doğruluğu %98,4'tür. DenseNet121'de bu değerler %99,4 ve %99,1'dir. Model seçimi ve
erken durdurma yalnızca doğrulama kümesiyle yapıldığı için test sonucu iyimser değildir.
Küçük düşüş, doğrulama kümesine dolaylı uyum (en iyi epoch'un buna göre seçilmesi) ile
açıklanabilir.
