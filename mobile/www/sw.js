// Service worker: PWA olarak (ör. iPhone'da "Ana Ekrana Ekle") internetsiz çalışabilmesi için
// uygulamanın tüm dosyalarını ilk açılışta önbelleğe alır. APK içinde kullanılmaz.
// Model veya kod değişince VERSION'ı artır; eski önbellek silinir ve yenisi indirilir.

const VERSION = "v4";
const CACHE = `bayrak-${VERSION}`;
const FILES = [
  "./", "index.html", "manifest.webmanifest", "css/app.css",
  "js/app.js", "js/predictor.js", "js/preprocess.js", "js/capture.js",
  "vendor/ort.wasm.bundle.min.js", "vendor/ort-wasm-simd-threaded.wasm",
  "data/model/model.onnx", "data/model/model_info.json",
  "data/countries.json", "data/country_facts.json",
  "data/examples/brazil.png", "data/examples/canada.png",
  "data/examples/japan.png", "data/examples/turkey.png",
  "icons/icon-192.png", "icons/icon-512.png", "icons/apple-touch-icon.png",
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

// Önce önbellek, yoksa ağ
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  e.respondWith(
    caches.match(e.request, { ignoreSearch: true }).then((hit) => hit || fetch(e.request)),
  );
});
