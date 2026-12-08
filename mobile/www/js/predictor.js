// ONNX tahminci (telefonda çalışır)
// =================================
// Model, onnxruntime-web ile doğrudan cihazda (WebAssembly) çalışır; internet gerekmez.
// Ön işleme ayarları model_info.json'dan okunur, böylece eğitimdekiyle aynı kalır.

import * as ort from "../vendor/ort.wasm.bundle.min.js";
import { resizeBilinear, toTensorData, readPixels } from "./preprocess.js";

// Uygulama içindeki WebView'de çoklu iş parçacığı (SharedArrayBuffer) kullanılamıyor
ort.env.wasm.numThreads = 1;
// Yalnızca .wasm dosyasının yerini söylüyoruz; JS yapıştırıcı kodu paketin içinde geliyor
ort.env.wasm.wasmPaths = { wasm: new URL("../vendor/ort-wasm-simd-threaded.wasm", import.meta.url).href };

// Renk doğrulaması (app/onnx_predictor.py ile aynı; gerekçesi orada):
// Model "Kolombiya" dediği halde görüntüde kırmızı neredeyse yoksa (ör. ters Ukrayna bayrağı)
// bu tanıdığımız bir bayrak değildir.
const REQUIRED_RED_RATIO = { Colombia: 0.02 };

// 224x224 RGB baytlarında kırmızı sayılan piksellerin oranı
function redRatio(rgb) {
  let red = 0;
  const n = rgb.length / 3;
  for (let i = 0; i < rgb.length; i += 3) {
    const r = rgb[i], g = rgb[i + 1], b = rgb[i + 2];
    if (r > 1.3 * b && r > 1.3 * g && r > 90) red++;
  }
  return red / n;
}

export class FlagPredictor {
  static async load(baseUrl) {
    const p = new FlagPredictor();
    p.info = await (await fetch(baseUrl + "model_info.json")).json();
    const modelBytes = await (await fetch(baseUrl + "model.onnx")).arrayBuffer();
    p.session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
    p.inputName = p.session.inputNames[0];
    p.classNames = p.info.class_names;
    p.size = p.info.img_size;
    return p;
  }

  // canvas: modelin bakacağı (kırpılmış) görsel, tam çözünürlükte
  async predict(canvas, topK = 5) {
    const t0 = performance.now();
    const size = this.size;
    const rgb = resizeBilinear(readPixels(canvas), canvas.width, canvas.height, size, size);
    const input = new ort.Tensor("float32", toTensorData(rgb, size, this.info.mean, this.info.std),
                                 [1, 3, size, size]);
    const out = await this.session.run({ [this.inputName]: input });
    const logits = out[this.session.outputNames[0]].data;
    // Softmax (en büyük değeri çıkarmak taşmayı önler)
    let max = -Infinity;
    for (const v of logits) if (v > max) max = v;
    const exp = Array.from(logits, (v) => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0);
    const probs = exp.map((v) => v / sum);
    const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]).slice(0, topK);
    const best = this.classNames[order[0]];
    const minRed = REQUIRED_RED_RATIO[best];
    return {
      top: order.map((i) => [this.classNames[i], probs[i]]),
      // true: en olası ülkenin bayrağında olması gereken renk görüntüde yok
      colorMismatch: minRed !== undefined && redRatio(rgb) < minRed,
      ms: performance.now() - t0,
    };
  }
}
