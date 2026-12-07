# Bayrak Tanıma: Mobil uygulama (Android APK + PWA)

Streamlit uygulamasının (`app/`) telefonda **internetsiz** çalışan sürümü. Arayüz HTML/JS ile
yazıldı. Model (`app/model/model.onnx`) telefonun içinde **onnxruntime-web** (WebAssembly)
ile çalışır. Fotoğraflar hiçbir yere gönderilmez.

Aynı kod iki şekilde kullanılır:

- **Android APK**: Capacitor, `www/` klasörünü bir Android uygulamasının içine paketler.
- **PWA**: `www/` klasörü bir web sunucusuna (ör. GitHub Pages) konur. iPhone'da Safari'den
  açılıp "Ana Ekrana Ekle" denir. İlk açılıştan sonra internetsiz de çalışır (`sw.js`).

## Klasörler

| Yol | İçerik |
| --- | --- |
| `www/index.html`, `www/css/`, `www/js/` | Uygulamanın kendisi |
| `www/js/preprocess.js` | Ön işleme. Pillow'un BILINEAR küçültmesinin birebir aynısı, sonuçlar Python sürümüyle aynı çıkar |
| `www/js/predictor.js` | ONNX modelini çalıştırır |
| `www/js/capture.js` | Çerçeveli kamera ve galeri kırpma aracı |
| `www/data/`, `www/vendor/` | `app/` klasöründen ve onnxruntime-web'den **kopyalanır** (git'e girmez) |
| `android/` | Capacitor'ın Android projesi |
| `scripts/copy-assets.mjs` | Model, ülke bilgileri ve örnekleri `www/` içine kopyalar |
| `scripts/make_icons.py` | Uygulama simgelerini ve açılış ekranını üretir |

## Gerekenler

- Node.js (npm ile)
- Java 21 (JDK)
- Android SDK (`%LOCALAPPDATA%\Android\Sdk`), platform 37 ve build-tools 37.
  `android/local.properties` dosyası SDK'nın yerini gösterir.

## Komutlar (`mobile` klasöründen)

```powershell
npm install            # ilk seferde bağımlılıkları kur
npm run serve          # tarayıcıda dene: http://localhost:8600
npm run android:apk    # APK üret
```

Üretilen APK: `android/app/build/outputs/apk/debug/app-debug.apk`

Model yeniden eğitilip `src/export.py` ile dışa aktarılırsa `npm run android:apk` yeterlidir.
Bu komut yeni modeli `app/model/` klasöründen kopyalar. PWA için ayrıca `www/sw.js` içindeki
`VERSION` değerini artırmak gerekir; yoksa telefonlar eski modeli önbellekten kullanmaya devam eder.

## APK'yı telefona kurmak

1. `app-debug.apk` dosyasını telefona at (USB, Google Drive, WhatsApp vb.).
2. Telefonda dosyaya dokun. Android "bilinmeyen kaynaklardan yükleme" izni isterse izin ver.
3. Uygulamayı aç. Kamera ilk açıldığında kamera izni sorulur.

Bu APK hata ayıklama (debug) imzalıdır. Kendi telefonuna kurmak ve göstermek için yeterlidir.
Google Play'e yüklemek için ayrıca imzalı bir "release" sürümü gerekir.
