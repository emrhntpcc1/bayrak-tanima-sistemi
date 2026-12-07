// Ön işleme
// =========
// Python tarafındaki onnx_predictor.py'nin JS karşılığı:
//   Resize(224x224, BILINEAR) -> 0-1 aralığı -> Normalize(mean, std) -> (1, 3, H, W)
//
// Neden kendi yeniden boyutlandırmamızı yazıyoruz?
// Tarayıcının canvas küçültmesi Pillow'un BILINEAR'ından farklı sonuç verir. Pillow büyük
// bir görseli küçültürken filtreyi genişletir (antialias); canvas ise farklı bir yöntem
// kullanır. Model Pillow ile hazırlanmış görsellerle eğitildiği için burada Pillow'un
// algoritmasını (libImaging/Resample.c) birebir uyguluyoruz: aynı fotoğraf hem
// bilgisayardaki uygulamada hem telefonda aynı olasılıkları verir.

const PRECISION_BITS = 32 - 8 - 2;          // Pillow'daki sabit nokta hassasiyeti
const ONE = 2 ** PRECISION_BITS;
const HALF = 2 ** (PRECISION_BITS - 1);

// Bilinear (üçgen) filtre, desteği 1
function triangle(x) {
  x = Math.abs(x);
  return x < 1 ? 1 - x : 0;
}

// Her çıktı pikseli için hangi girdi piksellerinin hangi ağırlıkla toplanacağını hesaplar
function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1 * filterscale;
  const ss = 1 / filterscale;
  const bounds = new Int32Array(outSize * 2);
  const ksize = Math.ceil(support) * 2 + 1;
  const kk = new Int32Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const w = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      w[x] = triangle((x + xmin - center + 0.5) * ss);
      ww += w[x];
    }
    for (let x = 0; x < xmax; x++) {
      const v = ww !== 0 ? w[x] / ww : w[x];
      // Pillow: kayan noktalı ağırlıkları yuvarlayarak tam sayıya çevirir
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}

const clip8 = (ss) => {
  const v = Math.floor(ss / ONE);
  return v < 0 ? 0 : v > 255 ? 255 : v;
};

// Yatay geçiş: (w x h, adım=stride bayt) -> (outW x h, RGB)
function horizontal(src, w, h, stride, outW) {
  const { bounds, kk, ksize } = coeffs(w, outW);
  const out = new Uint8Array(outW * h * 3);
  for (let y = 0; y < h; y++) {
    const row = y * w * stride;
    for (let xx = 0; xx < outW; xx++) {
      const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], k0 = xx * ksize;
      let r = HALF, g = HALF, b = HALF;
      for (let x = 0; x < xmax; x++) {
        const k = kk[k0 + x], p = row + (xmin + x) * stride;
        r += src[p] * k; g += src[p + 1] * k; b += src[p + 2] * k;
      }
      const o = (y * outW + xx) * 3;
      out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
    }
  }
  return out;
}

// Dikey geçiş: (w x h, adım=stride bayt) -> (w x outH, RGB)
function vertical(src, w, h, stride, outH) {
  const { bounds, kk, ksize } = coeffs(h, outH);
  const out = new Uint8Array(w * outH * 3);
  for (let yy = 0; yy < outH; yy++) {
    const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], k0 = yy * ksize;
    for (let x = 0; x < w; x++) {
      let r = HALF, g = HALF, b = HALF;
      for (let y = 0; y < ymax; y++) {
        const k = kk[k0 + y], p = ((ymin + y) * w + x) * stride;
        r += src[p] * k; g += src[p + 1] * k; b += src[p + 2] * k;
      }
      const o = (yy * w + x) * 3;
      out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
    }
  }
  return out;
}

// src: RGBA baytları (Uint8ClampedArray), w x h. Çıktı: RGB baytları, outW x outH
export function resizeBilinear(src, w, h, outW, outH) {
  const needH = outW !== w, needV = outH !== h;
  if (needH && needV) {
    // Pillow, yükseklik genişliğin iki katından fazla küçülüyorsa önce dikey geçişi yapar
    // (Resample.c, ImagingResampleInner). Ara sonuç 8 bite yuvarlandığı için sıra sonucu
    // az da olsa değiştirir; aynı kuralı uyguluyoruz.
    const verticalFirst = (h - outH) > 0 && (h - outH) > (w - outW) * 2;
    if (!verticalFirst) return vertical(horizontal(src, w, h, 4, outW), outW, h, 3, outH);
    return horizontal(vertical(src, w, h, 4, outH), w, outH, 3, outW);
  }
  if (needH) return horizontal(src, w, h, 4, outW);
  if (needV) return vertical(src, w, h, 4, outH);
  // Boyut değişmiyorsa yalnızca RGBA -> RGB
  const out = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < w * h * 4; i += 4, j += 3) {
    out[j] = src[i]; out[j + 1] = src[i + 1]; out[j + 2] = src[i + 2];
  }
  return out;
}

// RGB baytları -> modelin beklediği (1, 3, H, W) float32 tensör verisi
export function toTensorData(rgb, size, mean, std) {
  const n = size * size;
  const data = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const m = Math.fround(mean[c]), s = Math.fround(std[c]);
    for (let i = 0; i < n; i++) {
      data[c * n + i] = (Math.fround(rgb[i * 3 + c] / 255) - m) / s;
    }
  }
  return data;
}

// Bir canvas'ın piksellerini okur (renk alanı dönüşümü olmadan, sRGB)
export function readPixels(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
}
