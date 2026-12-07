// Model, ülke verileri, örnek görseller ve onnxruntime dosyalarını www/ içine kopyalar.
// Asıl kaynak app/ klasörüdür (Streamlit uygulamasıyla aynı dosyalar); model yeniden
// eğitilip dışa aktarılınca bu betiği (npm run assets) çalıştırmak yeterlidir.
//
// Çalıştırma (mobile klasöründen): npm run assets

import { cpSync, mkdirSync, rmSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const mobile = join(here, "..");
const app = join(mobile, "..", "app");
const www = join(mobile, "www");
const ortDist = join(mobile, "node_modules", "onnxruntime-web", "dist");

function copy(from, to) {
  mkdirSync(dirname(to), { recursive: true });
  cpSync(from, to, { recursive: true });
  console.log("  ", to.replace(mobile, "mobile"));
}

rmSync(join(www, "data"), { recursive: true, force: true });
rmSync(join(www, "vendor"), { recursive: true, force: true });

copy(join(app, "model", "model.onnx"), join(www, "data", "model", "model.onnx"));
copy(join(app, "model", "model_info.json"), join(www, "data", "model", "model_info.json"));
copy(join(app, "countries.json"), join(www, "data", "countries.json"));
copy(join(app, "country_facts.json"), join(www, "data", "country_facts.json"));
for (const f of readdirSync(join(app, "examples"))) {
  copy(join(app, "examples", f), join(www, "data", "examples", f));
}
// Tek iş parçacıklı WASM sürümü yeterli (WebGPU/WebGL gerekmiyor)
// .mjs yerine .js adıyla kopyalıyoruz: Android WebView'in yerel sunucusu .js dosyalarını
// kesin olarak JavaScript türüyle sunar (modül olarak yüklenebilmesi için gerekli)
copy(join(ortDist, "ort.wasm.bundle.min.mjs"), join(www, "vendor", "ort.wasm.bundle.min.js"));
copy(join(ortDist, "ort-wasm-simd-threaded.wasm"), join(www, "vendor", "ort-wasm-simd-threaded.wasm"));
