// Bayrak yakalama: çerçeveli kamera ve kırpma aracı
// =================================================
// Streamlit sürümündeki components/flag_capture.js'in uygulama içi karşılığı.
//   setupCamera: Arka kamerayı açar, üstüne 3:2 çerçeve çizer. "Çek" deyince SADECE
//                çerçevenin içi (tam çözünürlükte bir canvas) onPhoto'ya verilir.
//   setupCrop:   Görselin üstünde sürüklenip boyutlandırılabilen çerçeve. Çerçeve
//                bırakıldığında konumu (0-1 oranlar) onRect'e verilir.
// İkisi de { destroy() } döndürür; sayfadan çıkarken kamera bu sayede kapanır.

const FRAME_RATIO = 3 / 2;   // bayrakların çoğunun en/boy oranı
const MIN_SIZE = 0.12;       // kırpma çerçevesinin en küçük boyu (görselin oranı olarak)

function el(tag, cls, parent, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

function addCorners(frame) {
  for (const c of ["tl", "tr", "bl", "br"]) el("span", `fc-corner fc-${c}`, frame);
}

// ------------------------------------------------------------------ Kamera
export function setupCamera(root, onPhoto) {
  const stage = el("div", "fc-stage fc-idle", root);
  const video = el("video", "", stage);
  video.setAttribute("playsinline", "");   // iOS: tam ekrana geçmeden sayfada oynat
  video.muted = true;
  video.autoplay = true;
  // Android WebView'in varsayılan oynat simgesi yerine saydam bir kapak görseli
  video.poster = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
  const frame = el("div", "fc-frame", stage);
  addCorners(frame);
  el("div", "fc-hint", root, "Bayrağı çerçevenin içine oturt, sadece çerçevenin içi kullanılır.");
  const bar = el("div", "fc-bar", root);
  const startBtn = el("button", "btn primary", bar, "📷 Kamerayı aç");
  const shootBtn = el("button", "btn primary", bar, "📸 Çek");
  shootBtn.style.display = "none";
  const msg = el("div", "fc-msg", root);

  let stream = null;
  let geom = null; // çerçevenin videoya göre konumu (0-1 oranlar)
  let destroyed = false;

  function layout() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return;
    const ar = vw / vh;
    const availW = root.clientWidth || 360;
    const maxH = Math.max(260, window.innerHeight * 0.6);
    let w = availW, h = w / ar;
    if (h > maxH) { h = maxH; w = h * ar; }
    stage.style.width = `${w}px`;
    stage.style.height = `${h}px`;
    // Çerçeve: genişliğin %86'sı, yüksekliğin %80'ini aşmayacak şekilde 3:2
    let fw = w * 0.86, fh = fw / FRAME_RATIO;
    if (fh > h * 0.8) { fh = h * 0.8; fw = fh * FRAME_RATIO; }
    const fx = (w - fw) / 2, fy = (h - fh) / 2;
    Object.assign(frame.style, { left: `${fx}px`, top: `${fy}px`, width: `${fw}px`, height: `${fh}px` });
    geom = { x: fx / w, y: fy / h, w: fw / w, h: fh / h };
  }

  async function start() {
    msg.textContent = "";
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      msg.textContent = "Bu cihaz kamerayı açamıyor. \"Galeri\" seçeneğinden fotoğraf seçebilirsin.";
      return;
    }
    startBtn.disabled = true;
    startBtn.textContent = "Kamera açılıyor…";
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      if (destroyed) { s.getTracks().forEach((t) => t.stop()); return; }
      stream = s;
      video.srcObject = stream;
      await video.play().catch(() => {});
      stage.classList.remove("fc-idle");
      startBtn.style.display = "none";
      shootBtn.style.display = "";
      layout();
    } catch (err) {
      startBtn.disabled = false;
      startBtn.textContent = "📷 Kamerayı aç";
      msg.textContent = err && err.name === "NotAllowedError"
        ? "Kamera izni verilmedi. Ayarlardan uygulamaya kamera izni verip tekrar dene ya da \"Galeri\"yi kullan."
        : "Kamera açılamadı. \"Galeri\" seçeneğinden fotoğraf seçebilirsin.";
    }
  }

  function shoot() {
    if (!geom || !video.videoWidth) return;
    const vw = video.videoWidth, vh = video.videoHeight;
    const sx = Math.round(geom.x * vw), sy = Math.round(geom.y * vh);
    const sw = Math.round(geom.w * vw), sh = Math.round(geom.h * vh);
    const canvas = document.createElement("canvas");
    canvas.width = sw;
    canvas.height = sh;
    canvas.getContext("2d").drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);
    // Çekim anını kısa bir parlamayla göster
    stage.classList.add("fc-flash");
    setTimeout(() => stage.classList.remove("fc-flash"), 150);
    shootBtn.textContent = "📸 Tekrar çek";
    onPhoto(canvas);
  }

  video.addEventListener("loadedmetadata", layout);
  window.addEventListener("resize", layout);
  startBtn.onclick = start;
  shootBtn.onclick = shoot;

  return {
    destroy() {
      destroyed = true;
      window.removeEventListener("resize", layout);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = null;
    },
  };
}

// ------------------------------------------------------------------ Kırpma
export function setupCrop(root, src, onRect) {
  // Katmanlar: clip (görsel + karartma, taşanı keser) ve üstünde çerçeve (tutamaklar
  // kenardan taşabilsin diye kesilmez; aksi halde parmakla tutulacak alan çok küçülür)
  const stage = el("div", "fc-stage fc-crop", root);
  const clip = el("div", "fc-clip", stage);
  const img = el("img", "", clip);
  img.draggable = false;
  img.alt = "Seçilen fotoğraf";
  img.src = src;
  const shade = el("div", "fc-shade", clip);
  const frame = el("div", "fc-frame fc-movable", stage);
  addCorners(frame);
  const handles = {};
  for (const c of ["tl", "tr", "bl", "br"]) handles[c] = el("span", `fc-handle fc-h-${c}`, frame);
  const bar = el("div", "fc-bar", root);
  el("span", "fc-note", bar, "Çerçeveyi sürükle, köşelerden boyutlandır.");
  const resetBtn = el("button", "btn", bar, "Tümünü kullan");

  let rect = { x: 0, y: 0, w: 1, h: 1 };

  function draw() {
    const pos = {
      left: `${rect.x * 100}%`, top: `${rect.y * 100}%`,
      width: `${rect.w * 100}%`, height: `${rect.h * 100}%`,
    };
    Object.assign(frame.style, pos);
    Object.assign(shade.style, pos);
  }
  draw();

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  let drag = null;

  function onDown(e, kind) {
    e.preventDefault();
    e.stopPropagation();
    const box = clip.getBoundingClientRect();
    drag = { kind, box, start: { ...rect }, px: e.clientX, py: e.clientY };
    // Parmak çerçevenin dışına kaysa bile sürükleme devam etsin
    try { frame.setPointerCapture(e.pointerId); } catch (_) { /* eski tarayıcılar */ }
  }
  function onMove(e) {
    if (!drag) return;
    const dx = (e.clientX - drag.px) / drag.box.width;
    const dy = (e.clientY - drag.py) / drag.box.height;
    const s = drag.start;
    if (drag.kind === "move") {
      rect.x = clamp(s.x + dx, 0, 1 - s.w);
      rect.y = clamp(s.y + dy, 0, 1 - s.h);
    } else {
      let x1 = s.x, y1 = s.y, x2 = s.x + s.w, y2 = s.y + s.h;
      if (drag.kind.includes("l")) x1 = clamp(x1 + dx, 0, x2 - MIN_SIZE);
      if (drag.kind.includes("r")) x2 = clamp(x2 + dx, x1 + MIN_SIZE, 1);
      if (drag.kind.includes("t")) y1 = clamp(y1 + dy, 0, y2 - MIN_SIZE);
      if (drag.kind.includes("b")) y2 = clamp(y2 + dy, y1 + MIN_SIZE, 1);
      rect = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
    }
    draw();
  }
  function onUp(e) {
    if (!drag) return;
    onMove(e); // hızlı sürüklemede ara hareket olayı gelmeyebilir; bırakılan yeri de işle
    drag = null;
    onRect({ ...rect });
  }
  function onCancel() {
    if (!drag) return;
    drag = null;
    onRect({ ...rect });
  }

  frame.addEventListener("pointerdown", (e) => onDown(e, "move"));
  for (const [c, h] of Object.entries(handles)) h.addEventListener("pointerdown", (e) => onDown(e, c));
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onCancel);
  resetBtn.onclick = () => { rect = { x: 0, y: 0, w: 1, h: 1 }; draw(); onRect({ ...rect }); };

  return {
    destroy() {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
    },
  };
}
