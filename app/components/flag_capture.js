// Bayrak yakalama bileşeni (st.components.v2)
// ============================================
// İki modu var:
//   camera: Arka kamerayı sayfada açar, üstüne 3:2 bir çerçeve çizer.
//           "Çek" deyince SADECE çerçevenin içi JPEG olarak Python'a gönderilir.
//   crop:   Yüklenen fotoğrafın üstünde sürüklenip boyutlandırılabilen bir çerçeve.
//           Çerçevenin konumu (0-1 arası oranlar) Python'a gönderilir; kırpmayı
//           Python tam çözünürlüklü görsel üzerinde yapar.
//
// Streamlit bu fonksiyonu her yeniden çalıştırmada tekrar çağırır (aynı parentElement ile).
// Bu yüzden kurulumu bir kez yapıp durumu kök elemanda (root.__fc) saklıyoruz;
// aksi halde kamera her etkileşimde kapanıp açılırdı.

const FRAME_RATIO = 3 / 2;   // bayrakların çoğunun en/boy oranı
const MIN_SIZE = 0.12;       // kırpma çerçevesinin en küçük boyu (görselin oranı olarak)

export default function (component) {
  const { parentElement, data, setStateValue } = component;
  const root = parentElement.querySelector(".fc-root");
  const sig = data.mode === "crop" ? `crop:${data.id}` : "camera";

  if (!root.__fc || root.__fc.sig !== sig) {
    if (root.__fc) root.__fc.destroy();
    root.innerHTML = "";
    root.__fc = data.mode === "crop"
      ? setupCrop(root, data, setStateValue)
      : setupCamera(root, setStateValue);
    root.__fc.sig = sig;
  }
  // Streamlit yalnızca en son döndürülen temizleme fonksiyonunu (sayfadan kalkarken) çağırır
  return () => {
    if (root.__fc) root.__fc.destroy();
    root.__fc = null;
  };
}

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
function setupCamera(root, setStateValue) {
  const stage = el("div", "fc-stage fc-idle", root);
  const video = el("video", "", stage);
  video.setAttribute("playsinline", "");   // iOS: tam ekrana geçmeden sayfada oynat
  video.muted = true;
  video.autoplay = true;
  const frame = el("div", "fc-frame", stage);
  addCorners(frame);
  el("div", "fc-hint", root, "Bayrağı çerçevenin içine oturt, sadece çerçevenin içi kullanılır.");
  const bar = el("div", "fc-bar", root);
  const startBtn = el("button", "fc-btn fc-primary", bar, "📷 Kamerayı aç");
  const shootBtn = el("button", "fc-btn fc-primary", bar, "📸 Çek");
  shootBtn.style.display = "none";
  const msg = el("div", "fc-msg", root);

  let stream = null;
  let geom = null; // çerçevenin videoya göre konumu (0-1 oranlar)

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
      msg.textContent = "Bu tarayıcı kamerayı açamıyor. \"Galeri\" seçeneğinden fotoğraf yükleyebilirsin.";
      return;
    }
    startBtn.disabled = true;
    startBtn.textContent = "Kamera açılıyor…";
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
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
        ? "Kamera izni verilmedi. Tarayıcı ayarlarından izin verip tekrar dene ya da \"Galeri\"yi kullan."
        : "Kamera açılamadı. \"Galeri\" seçeneğinden fotoğraf yükleyebilirsin.";
    }
  }

  function shoot() {
    if (!geom || !video.videoWidth) return;
    const vw = video.videoWidth, vh = video.videoHeight;
    const sx = geom.x * vw, sy = geom.y * vh, sw = geom.w * vw, sh = geom.h * vh;
    const outW = Math.round(Math.min(sw, 1024)), outH = Math.round(outW / FRAME_RATIO);
    const canvas = document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    canvas.getContext("2d").drawImage(video, sx, sy, sw, sh, 0, 0, outW, outH);
    // Çekim anını kısa bir parlamayla göster
    stage.classList.add("fc-flash");
    setTimeout(() => stage.classList.remove("fc-flash"), 150);
    shootBtn.textContent = "📸 Tekrar çek";
    // t: aynı kareyi iki kez çekince de Python yeni bir değer görsün
    setStateValue("photo", { src: canvas.toDataURL("image/jpeg", 0.92), t: Date.now() });
  }

  video.addEventListener("loadedmetadata", layout);
  window.addEventListener("resize", layout);
  startBtn.onclick = start;
  shootBtn.onclick = shoot;

  return {
    destroy() {
      window.removeEventListener("resize", layout);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = null;
    },
  };
}

// ------------------------------------------------------------------ Kırpma
function setupCrop(root, data, setStateValue) {
  // Katmanlar: clip (görsel + karartma, taşanı keser) ve üstünde çerçeve (tutamaklar
  // kenardan taşabilsin diye kesilmez; aksi halde parmakla tutulacak alan çok küçülür)
  const stage = el("div", "fc-stage fc-crop", root);
  const clip = el("div", "fc-clip", stage);
  const img = el("img", "", clip);
  img.draggable = false;
  img.alt = "Yüklenen fotoğraf";
  img.src = data.src;
  const shade = el("div", "fc-shade", clip);
  const frame = el("div", "fc-frame fc-movable", stage);
  addCorners(frame);
  const handles = {};
  for (const c of ["tl", "tr", "bl", "br"]) handles[c] = el("span", `fc-handle fc-h-${c}`, frame);
  const bar = el("div", "fc-bar", root);
  el("span", "fc-note", bar, "Çerçeveyi sürükle, köşelerden boyutlandır.");
  const resetBtn = el("button", "fc-btn", bar, "Tümünü kullan");

  // Başlangıç: önceki seçim varsa o, yoksa görselin tamamı
  let rect = data.rect ? { ...data.rect } : { x: 0, y: 0, w: 1, h: 1 };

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
    const box = stage.getBoundingClientRect();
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
    send();
  }
  function onCancel() {
    if (!drag) return;
    drag = null;
    send();
  }
  function send() {
    const r = (v) => Math.round(v * 10000) / 10000;
    setStateValue("rect", { x: r(rect.x), y: r(rect.y), w: r(rect.w), h: r(rect.h) });
  }

  frame.addEventListener("pointerdown", (e) => onDown(e, "move"));
  for (const [c, h] of Object.entries(handles)) h.addEventListener("pointerdown", (e) => onDown(e, c));
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onCancel);
  resetBtn.onclick = () => { rect = { x: 0, y: 0, w: 1, h: 1 }; draw(); send(); };

  return {
    destroy() {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
    },
  };
}
