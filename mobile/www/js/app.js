// Bayrak Tanıma - mobil uygulama (Android APK ve PWA)
// ===================================================
// Streamlit uygulamasının (app/streamlit_app.py) telefonda çevrimdışı çalışan sürümü.
// Üç ekran vardır ve adres çubuğundaki # kısmıyla gezilir; böylece Android'in geri tuşu
// ve tarayıcının geri düğmesi doğal olarak çalışır:
//   #/            Ana menü
//   #/recognize   Bayrak tanıma (kamera, galeri, örnekler)
//   #/countries   Ülke listesi
//   #/country/X   Bir ülkenin 10 temel bilgisi
//
// Model telefonun içinde çalışır (predictor.js); fotoğraflar hiçbir yere gönderilmez.

import { FlagPredictor } from "./predictor.js";
import { setupCamera, setupCrop } from "./capture.js";

// Eşikler Streamlit sürümüyle aynı (gerekçeleri app/streamlit_app.py içinde)
const CONFIDENCE_THRESHOLD = 0.50;
const NOT_FLAG_THRESHOLD = 0.20;

const FACT_FIELDS = [
  ["baskent", "🏛️ Başkent"],
  ["kurulus", "📅 Kuruluş"],
  ["kurucu", "👤 Kurucu / Önder"],
  ["yonetim", "⚖️ Yönetim biçimi"],
  ["dil", "🗣️ Resmî dil"],
  ["nufus", "👥 Nüfus"],
  ["yuzolcumu", "🗺️ Yüzölçümü"],
  ["para", "💰 Para birimi"],
  ["bayrak", "🏳️ Bayrağın anlamı"],
  ["ilginc", "💡 İlginç bilgi"],
];

const CONTINENT_ORDER = ["Avrupa", "Avrupa/Asya", "Asya", "Kuzey Amerika",
                         "Güney Amerika", "Afrika", "Okyanusya"];

const EXAMPLES = ["brazil", "canada", "japan", "turkey"].map((n) => `data/examples/${n}.png`);

const view = document.getElementById("view");
let COUNTRIES = {}, FACTS = {}, CLASS_NAMES = [];
let predictorPromise = null;
let cleanup = [];   // sayfadan çıkarken çalışacak temizlik fonksiyonları (ör. kamerayı kapat)

// ------------------------------------------------------------ yardımcılar
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// 'TR' -> 🇹🇷  (bayrak emojisi iki "bölge harfi"nden oluşur)
const flagEmoji = (iso2) => [...iso2.toUpperCase()]
  .map((c) => String.fromCodePoint(0x1F1E6 + c.charCodeAt(0) - 65)).join("");

const trName = (name) => (COUNTRIES[name] ? COUNTRIES[name].tr : name);
const displayName = (name) => {
  const c = COUNTRIES[name];
  return c ? `${flagEmoji(c.iso2)} ${c.tr}` : name;
};
const pct = (p, digits = 0) => (p * 100).toFixed(digits).replace(".", ",");

// Türkçe küçük harf ve alfabetik sıralama (ör. "Çin", "Cezayir"den sonra gelir)
const trLower = (s) => s.replace(/I/g, "ı").replace(/İ/g, "i").toLocaleLowerCase("tr");
const collator = new Intl.Collator("tr");

function el(html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}

function header(title, back) {
  const backs = back.map(([label, href]) => `<a class="btn small" href="${href}">${label}</a>`).join("");
  return `<div class="topbar">${backs}</div><h1>${title}</h1>`;
}

function getPredictor() {
  if (!predictorPromise) predictorPromise = FlagPredictor.load("data/model/");
  return predictorPromise;
}

// ------------------------------------------------------------ 10 temel bilgi
function factsHtml(name, title) {
  const facts = FACTS[name];
  if (!facts) return `<div class="notice">Bu ülke için henüz bilgi eklenmedi.</div>`;
  const rows = FACT_FIELDS.map(([key, label]) => `
    <div class="fact"><div class="fact-label">${label}</div>
    <div class="fact-value">${esc(facts[key] || "—")}</div></div>`).join("");
  return `
    <h2>${title || `📚 ${esc(trName(name))} hakkında 10 temel bilgi`}</h2>
    <div class="facts">${rows}</div>
    <p class="caption">Nüfus değerleri yaklaşık ve yuvarlanmış güncel tahminlerdir.</p>`;
}

// ================================================================== Ana menü
function pageHome() {
  view.innerHTML = `
    <h1 class="home-title">🏳️ Bayrak Tanıma</h1>
    <p>Ne yapmak istersin?</p>
    <a class="menu-btn" href="#/recognize">📷&nbsp; Bayrak Tanıma</a>
    <p class="caption">Bir bayrağın fotoğrafını çek ya da galeriden seç, hangi ülkeye ait olduğunu söyleyeyim.</p>
    <a class="menu-btn" href="#/countries">🌍&nbsp; Ülkeler Hakkında Bilgi Al</a>
    <p class="caption">Tanıdığım ${CLASS_NAMES.length} ülkeden birini seç, o ülkeye ait 10 temel bilgiyi göstereyim.</p>`;
}

// ================================================================== Bayrak tanıma
function pageRecognize() {
  view.innerHTML = `
    ${header("📷 Bayrak Tanıma", [["← Ana menü", "#/"]])}
    <p>Bir bayrağın fotoğrafını çek ya da galeriden seç, hangi ülkeye ait olduğunu söyleyeyim.
       <b>${CLASS_NAMES.length} ülkeyi</b> tanıyabiliyorum.</p>
    <div class="segmented" role="tablist">
      <button data-src="camera">📷 Kamera</button>
      <button data-src="gallery">🖼️ Galeri</button>
      <button data-src="examples">✨ Örnekler</button>
    </div>
    <div id="source"></div>
    <div id="result"></div>
    <details class="expander">
      <summary>Nasıl çalışıyor?</summary>
      <ul>
        <li>Model: <b>MobileNetV3</b> (transfer learning ile eğitilmiş CNN)</li>
        <li>Girdi: 224×224 piksel RGB görüntü</li>
        <li>Model telefonun içinde çalışır; fotoğraf hiçbir yere gönderilmez, internet gerekmez.</li>
        <li>Modelin güveni %${pct(CONFIDENCE_THRESHOLD)}'nin altındaysa tahmin yerine uyarı gösterilir;
            %${pct(NOT_FLAG_THRESHOLD)}'nin de altındaysa görüntüde bayrak olmadığı söylenir.</li>
        <li>Renk kontrolü: Model "Kolombiya" dediği halde görüntüde kırmızı yoksa
            (ör. ters tutulmuş Ukrayna bayrağı) bayrak bulunamadı denir.</li>
        <li>Sınırlılık: Model yalnızca listedeki ülkeleri bilir; başka bir bayrak gösterilirse
            en çok benzeyen ülkeyi söyler.</li>
      </ul>
    </details>`;

  const sourceEl = view.querySelector("#source");
  const resultEl = view.querySelector("#result");
  const tabs = view.querySelectorAll(".segmented button");
  let sourceCleanup = null;
  let runId = 0;   // eski bir tahmin geç biterse yenisinin üstüne yazmasın

  // Modeli arka planda şimdiden yüklemeye başla
  getPredictor().catch(() => {});

  // scroll: sonuç gelince sayfa sonuç kartına kaysın mı? Kırpma çerçevesi oynatılırken
  // kaymamalı; yoksa kullanıcı çerçeveye her dokunduğunda sayfa aşağı atlıyor.
  async function analyze(canvas, { scroll = true } = {}) {
    const id = ++runId;
    if (resultEl.childElementCount) {
      // Önceki sonucu silmek yerine soluklaştırıyoruz: sayfanın boyu değişip kaymasın
      resultEl.classList.add("updating");
    } else {
      resultEl.innerHTML = `<div class="loading">🔍 İnceliyorum…</div>`;
    }
    try {
      const predictor = await getPredictor();
      const { top, colorMismatch, ms } = await predictor.predict(canvas, 5);
      if (id !== runId) return;
      resultEl.classList.remove("updating");
      showPrediction(resultEl, canvas, top, colorMismatch, ms, scroll);
    } catch (err) {
      resultEl.classList.remove("updating");
      console.error(err);
      if (id === runId) resultEl.innerHTML = `<div class="notice error">Model çalıştırılamadı: ${esc(err.message || err)}</div>`;
    }
  }

  function select(src) {
    tabs.forEach((b) => b.classList.toggle("active", b.dataset.src === src));
    if (sourceCleanup) sourceCleanup();
    sourceCleanup = null;
    runId++;
    sourceEl.innerHTML = "";
    resultEl.innerHTML = "";
    resultEl.classList.remove("updating");
    if (src === "camera") {
      const cam = setupCamera(sourceEl, analyze);
      sourceCleanup = () => cam.destroy();
    } else if (src === "gallery") {
      sourceCleanup = setupGallery(sourceEl, analyze, resultEl);
    } else {
      setupExamples(sourceEl, analyze);
    }
  }

  tabs.forEach((b) => (b.onclick = () => select(b.dataset.src)));
  select("camera");
  cleanup.push(() => { if (sourceCleanup) sourceCleanup(); });
}

// Galeriden fotoğraf seç + kırpma çerçevesi
function setupGallery(root, analyze, resultEl) {
  root.innerHTML = `
    <label class="file-pick btn primary">🖼️ Galeriden fotoğraf seç
      <input type="file" accept="image/*" hidden>
    </label>
    <div class="crop-area"></div>`;
  const input = root.querySelector("input");
  const area = root.querySelector(".crop-area");
  let crop = null, url = null;

  input.onchange = async () => {
    const file = input.files && input.files[0];
    if (!file) return;
    if (crop) crop.destroy();
    if (url) URL.revokeObjectURL(url);
    area.innerHTML = "";
    resultEl.innerHTML = "";
    let bitmap;
    try {
      // Telefon fotoğraflarındaki EXIF yön bilgisi uygulanır (dikey çekimler yan yatmaz)
      bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch (_) {
      area.innerHTML = `<div class="notice error">Bu görsel okunamadı. Lütfen JPG veya PNG formatında başka bir fotoğraf dene.</div>`;
      return;
    }
    url = URL.createObjectURL(file);
    area.appendChild(el(`<p class="caption">Bayrağın etrafında başka şeyler varsa çerçeveyi sadece bayrağı kapsayacak şekilde daralt.</p>`));
    const cropRoot = document.createElement("div");
    area.appendChild(cropRoot);

    const W = bitmap.width, H = bitmap.height;
    let last = null;
    const run = (rect) => {
      // Çerçeveye dokunup hiç kaydırmadan bırakınca aynı tahmini yeniden yapmaya gerek yok
      const key = [rect.x, rect.y, rect.w, rect.h].map((v) => v.toFixed(4)).join();
      if (key === last) return;
      last = key;
      // Kırpma Python sürümündekiyle aynı yuvarlamayla, tam çözünürlüklü görsel üzerinde
      let x1 = Math.round(rect.x * W), y1 = Math.round(rect.y * H);
      let x2 = Math.round((rect.x + rect.w) * W), y2 = Math.round((rect.y + rect.h) * H);
      if (x2 - x1 < 8 || y2 - y1 < 8) { x1 = 0; y1 = 0; x2 = W; y2 = H; }   // anlamsız küçük seçim
      const canvas = document.createElement("canvas");
      canvas.width = x2 - x1;
      canvas.height = y2 - y1;
      canvas.getContext("2d").drawImage(bitmap, x1, y1, x2 - x1, y2 - y1, 0, 0, x2 - x1, y2 - y1);
      // Galeride sayfa kendiliğinden kaymaz: kullanıcı kırpma çerçevesiyle uğraşıyor olabilir,
      // sonuç çerçevenin hemen altında güncellenir
      analyze(canvas, { scroll: false });
    };
    crop = setupCrop(cropRoot, url, run);
    run({ x: 0, y: 0, w: 1, h: 1 });
  };

  return () => {
    if (crop) crop.destroy();
    if (url) URL.revokeObjectURL(url);
  };
}

// Hazır örnekler (düğmelerde ülke adı yok, yoksa cevabı önceden söylemiş oluruz)
function setupExamples(root, analyze) {
  root.innerHTML = `<div class="examples">${EXAMPLES.map((src, i) => `
    <button class="example" data-i="${i}"><img src="${src}" alt="Örnek ${i + 1}"><span>Örnek ${i + 1}</span></button>`).join("")}
  </div>`;
  root.querySelectorAll(".example").forEach((b) => {
    b.onclick = async () => {
      root.querySelectorAll(".example").forEach((x) => x.classList.toggle("active", x === b));
      const img = new Image();
      img.src = EXAMPLES[+b.dataset.i];
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.getContext("2d").drawImage(img, 0, 0);
      analyze(canvas);
    };
  });
}

function showPrediction(root, canvas, top, colorMismatch, ms, scroll = true) {
  const [bestName, bestProb] = top[0];
  // Model bir ülke söylese de o bayrakta olması gereken renk görüntüde yoksa
  // (ör. ters çevrilmiş Ukrayna -> "Kolombiya" ama kırmızı yok) bayrak bulunamadı sayılır.
  const noFlag = bestProb < NOT_FLAG_THRESHOLD || colorMismatch;
  const confident = bestProb >= CONFIDENCE_THRESHOLD && !noFlag;
  let card;
  if (confident) {
    const c = COUNTRIES[bestName] || {};
    card = `
      <div class="result-card ok">
        <div class="big">${c.iso2 ? flagEmoji(c.iso2) : "🏳️"}</div>
        <div class="title">${esc(c.tr || bestName)}</div>
        <div class="sub">%${pct(bestProb)} eminim · ${esc(c.continent || "")}</div>
      </div>`;
  } else if (noFlag) {
    card = `
      <div class="result-card noflag">
        <div class="big">🚫</div>
        <div class="title">Bayrak bulamadım</div>
        <div class="sub">Bu görüntü tanıdığım bayraklardan hiçbirine benzemiyor.<br>
        Bir bayrak çekiyorsan, bayrağı çerçeveye tam oturtup tekrar dene.</div>
      </div>`;
  } else {
    const guesses = top.slice(0, 3).map(([n]) => esc(displayName(n))).join(", ");
    card = `
      <div class="result-card unsure">
        <div class="big">🤔</div>
        <div class="title">Emin olamadım</div>
        <div class="sub">Bayrağı daha yakından, düz ve iyi ışıkta çekmeyi dene.<br>
        Aklıma gelenler: ${guesses}</div>
      </div>`;
  }

  // Emin değilsek ülke bilgilerini göstermiyoruz; yanlış ülkenin bilgisi kullanıcıyı yanıltır
  const facts = confident ? factsHtml(bestName) : "";
  const bars = top.map(([n, p]) => `
    <div class="bar-row">
      <div class="bar-label">${esc(displayName(n))} — %${pct(p, 1)}</div>
      <div class="bar"><div style="width:${(p * 100).toFixed(1)}%"></div></div>
    </div>`).join("");

  root.innerHTML = `
    ${card}
    ${facts}
    <details class="expander" ${confident ? "" : "open"}>
      <summary>Modelin baktığı görsel ve en olası 5 tahmin</summary>
      <div class="pred-detail">
        <figure><img class="preview" alt="Modelin baktığı görsel"><figcaption>Modelin baktığı görsel</figcaption></figure>
        <div>
          <b>${noFlag ? "Yine de en çok neye benzetti?" : "En olası 5 tahmin"}</b>
          ${bars}
          <p class="caption">⏱️ Tahmin süresi: ${Math.round(ms)} ms</p>
        </div>
      </div>
    </details>`;
  root.querySelector(".preview").src = canvas.toDataURL("image/jpeg", 0.88);
  if (scroll) root.firstElementChild.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ================================================================== Ülke listesi
function pageCountries() {
  view.innerHTML = `
    ${header("🌍 Ülkeler", [["← Ana menü", "#/"]])}
    <p>Tanıdığım <b>${CLASS_NAMES.length} ülkeden</b> birini seç, 10 temel bilgisini göstereyim.</p>
    <input class="search" type="search" placeholder="🔎 Ülke ara… (ör. Japonya)" autocomplete="off">
    <div id="list"></div>`;
  const input = view.querySelector(".search");
  const list = view.querySelector("#list");

  function render() {
    const q = trLower(input.value.trim());
    const byContinent = {};
    for (const name of CLASS_NAMES) {
      const c = COUNTRIES[name] || { tr: name, continent: "Diğer" };
      if (q && !trLower(c.tr).includes(q) && !name.toLowerCase().includes(q)) continue;
      (byContinent[c.continent || "Diğer"] ||= []).push(name);
    }
    const conts = Object.keys(byContinent);
    if (!conts.length) {
      list.innerHTML = `<div class="notice">Bu isimde bir ülke bulamadım.</div>`;
      return;
    }
    const order = [...CONTINENT_ORDER, ...conts.filter((c) => !CONTINENT_ORDER.includes(c)).sort()];
    list.innerHTML = order.filter((c) => byContinent[c]).map((cont) => {
      const names = byContinent[cont].sort((a, b) => collator.compare(trName(a), trName(b)));
      return `<h3>${esc(cont)} (${names.length})</h3><div class="country-grid">${names.map((n) =>
        `<a class="btn country" href="#/country/${encodeURIComponent(n)}">${esc(displayName(n))}</a>`).join("")}</div>`;
    }).join("");
  }
  input.oninput = render;
  render();
}

// ================================================================== Ülke detayı
function pageCountry(name) {
  if (!FACTS[name]) { location.replace("#/countries"); return; }
  const c = COUNTRIES[name] || {};
  view.innerHTML = `
    <div class="topbar"><a class="btn small" href="#/countries">← Ülke listesi</a><a class="btn small" href="#/">🏠 Ana menü</a></div>
    <div class="result-card info">
      <div class="big">${c.iso2 ? flagEmoji(c.iso2) : "🏳️"}</div>
      <div class="title">${esc(c.tr || name)}</div>
      <div class="sub">${esc(c.continent || "")}</div>
    </div>
    ${factsHtml(name, "📚 10 temel bilgi")}`;
}

// ------------------------------------------------------------------ Yönlendirme
function route() {
  cleanup.forEach((f) => f());
  cleanup = [];
  const hash = location.hash.replace(/^#\/?/, "");
  const [page, arg] = hash.split("/");
  if (page === "recognize") pageRecognize();
  else if (page === "countries") pageCountries();
  else if (page === "country") pageCountry(decodeURIComponent(arg || ""));
  else pageHome();
  window.scrollTo(0, 0);
}

async function main() {
  const [countries, facts, info] = await Promise.all([
    fetch("data/countries.json").then((r) => r.json()),
    fetch("data/country_facts.json").then((r) => r.json()),
    fetch("data/model/model_info.json").then((r) => r.json()),
  ]);
  COUNTRIES = countries;
  FACTS = facts;
  CLASS_NAMES = info.class_names;
  window.addEventListener("hashchange", route);
  route();
}

main().catch((err) => {
  console.error(err);
  view.innerHTML = `<div class="notice error">Uygulama başlatılamadı: ${esc(err.message || err)}</div>`;
});

// PWA: çevrimdışı çalışabilmesi için service worker (APK içinde gerekmez)
if ("serviceWorker" in navigator && !window.Capacitor && location.protocol === "https:") {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
