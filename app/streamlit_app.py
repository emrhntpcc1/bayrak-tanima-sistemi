"""
Bayrak Tanıma - Streamlit uygulaması
====================================
Uygulama üç ekrandan oluşur:

- Ana menü: "Bayrak Tanıma" ve "Ülkeler Hakkında Bilgi" seçenekleri alt alta.
- Bayrak tanıma: Kullanıcı bir bayrak fotoğrafı çeker veya galeriden seçer; model hangi
  ülkeye ait olduğunu tahmin eder ve sonucun altında o ülkenin 10 temel bilgisini gösterir.
- Ülkeler: Modelin tanıdığı 72 ülkenin listesi; bir ülke seçilince 10 temel bilgisi açılır.

Streamlit, web arayüzünü Python ile yazmamızı sağlar. Kod yukarıdan aşağıya
düz bir betik gibi çalışır; kullanıcı bir şey yaptığında (ör. fotoğraf yükleyince)
betik baştan tekrar çalışır ve ekran güncellenir. Hangi ekranda olduğumuzu
st.session_state içinde ("page") tutarız.

Görsel üç yoldan gelir: çerçeveli canlı kamera, galeriden yükleme (kırpma çerçeveli)
ve hazır örnekler. Çerçeveler modelin sadece bayrağı görmesini sağlar (flag_capture.py).

Model sunucu tarafında ONNX Runtime ile çalışır (onnx_predictor.py).
Ülke bilgileri country_facts.json dosyasındadır.

Yerelde çalıştırma (proje klasöründen):
    .venv\\Scripts\\streamlit run app\\streamlit_app.py
"""

import base64
import html
import io
import json
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from flag_capture import camera_capture, crop_selector
from onnx_predictor import FlagPredictor

APP_DIR = Path(__file__).resolve().parent

# Modelin en yüksek olasılığı bu değerin altındaysa "emin değilim" deriz.
# Test kümesinde yanlış tahminlerin çoğu %35'in altında güvenle yapıldı
# (results/<model>/confidence_hist.png); %50 bu hataların çoğunu kullanıcıdan gizler.
CONFIDENCE_THRESHOLD = 0.50

# En yüksek olasılık bunun da altındaysa görüntüde bayrak olmadığını varsayarız.
# Model "bayrak değil" diye bir sınıf bilmediği için bayrak olmayan görüntülerde
# olasılığı ülkelere dağıtır ve en yüksek değer genelde düşük kalır.
# Ölçüm: test kümesinde 680 doğru tahminin hiçbiri %20,7'nin altında değil;
# bayrak olmayan 56 fotoğrafın (Windows duvar kağıtları) ~%60'ı %20'nin altında kaldı.
# Sınırlılık: bazı bayrak olmayan fotoğraflar (ör. mavi gökyüzü -> "Arjantin" %75)
# yüksek güven alıyor; bunları ancak "bayrak değil" sınıfıyla yeniden eğitim çözer.
NOT_FLAG_THRESHOLD = 0.20

# Her ülke için gösterilen 10 temel bilgi: (country_facts.json'daki anahtar, ekrandaki başlık)
FACT_FIELDS = [
    ("baskent", "🏛️ Başkent"),
    ("kurulus", "📅 Kuruluş"),
    ("kurucu", "👤 Kurucu / Önder"),
    ("yonetim", "⚖️ Yönetim biçimi"),
    ("dil", "🗣️ Resmî dil"),
    ("nufus", "👥 Nüfus"),
    ("yuzolcumu", "🗺️ Yüzölçümü"),
    ("para", "💰 Para birimi"),
    ("bayrak", "🏳️ Bayrağın anlamı"),
    ("ilginc", "💡 İlginç bilgi"),
]

# Ülke listesinde kıtaların sırası
CONTINENT_ORDER = ["Avrupa", "Avrupa/Asya", "Asya", "Kuzey Amerika",
                   "Güney Amerika", "Afrika", "Okyanusya"]


# st.cache_resource: Model her etkileşimde değil, sunucu açılırken yalnızca bir kez yüklenir
@st.cache_resource
def load_predictor():
    return FlagPredictor(APP_DIR / "model")


@st.cache_data
def load_json(filename):
    with open(APP_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


predictor = load_predictor()
COUNTRIES = load_json("countries.json")
FACTS = load_json("country_facts.json")


def flag_emoji(iso2):
    """'TR' -> 🇹🇷  (Unicode'da bayrak emojisi iki 'bölge harfi'nden oluşur)"""
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in iso2.upper())


def display_name(english_name):
    """Modelin İngilizce sınıf adını ekranda gösterilecek Türkçe ada çevirir."""
    c = COUNTRIES.get(english_name)
    if c is None:  # countries.json'da yoksa İngilizce adı göster
        return english_name
    return f"{flag_emoji(c['iso2'])} {c['tr']}"


# ------------------------------------------------------------ Türkçe yardımcılar
_TR_ALPHABET = "abcçdefgğhıijklmnoöprsştuüvwxyz"
_TR_ORDER = {ch: i for i, ch in enumerate(_TR_ALPHABET)}


def tr_lower(text):
    """Türkçe küçük harfe çevirir ('I' -> 'ı', 'İ' -> 'i'; Python'un lower() bunu bilmez)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def tr_sort_key(text):
    """Türk alfabesine göre sıralama anahtarı (ör. 'Çin' 'Cezayir'den sonra gelir)."""
    return [_TR_ORDER.get(ch, 100 + ord(ch)) for ch in tr_lower(text)]


# ------------------------------------------------------------ Gezinme
# Hangi ekranda olduğumuzu session_state'te tutuyoruz. Düğmeler on_click ile bu değeri
# değiştirir; Streamlit ardından betiği baştan çalıştırır ve yeni ekran çizilir.
st.session_state.setdefault("page", "home")
st.session_state.setdefault("country", None)


def go(page, country=None):
    st.session_state.page = page
    st.session_state.country = country


def back_button(label="← Ana menü", page="home", key="back"):
    st.button(label, on_click=go, args=(page,), key=key)


# ------------------------------------------------------------ Gösterim yardımcıları
PREVIEW_WIDTH = 220  # önizlemenin ekrandaki genişliği (CSS pikseli)


def sharp_preview(image, caption):
    """
    Önizlemeyi keskin gösterir. st.image(width=220) resmi sunucuda tam 220 piksele
    küçültüyordu; telefonların Retina ekranında (1 nokta = 3 piksel) bu bulanık görünüyordu.
    Burada 3 katı çözünürlükte gönderip ekranda yine 220 noktaya sığdırıyoruz.
    Yalnızca görüntü içindir; model her zaman orijinal görseli kullanır.
    """
    preview = image.convert("RGB")
    preview.thumbnail((PREVIEW_WIDTH * 3, PREVIEW_WIDTH * 3))
    buf = io.BytesIO()
    preview.save(buf, "JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode()
    st.markdown(f"""
    <figure style="margin:0; text-align:center;">
      <img src="data:image/jpeg;base64,{b64}" alt="{caption}"
           style="width:100%; max-width:{PREVIEW_WIDTH}px; height:auto; border-radius:8px;">
      <figcaption style="font-size:14px; opacity:0.7; margin-top:4px;">{caption}</figcaption>
    </figure>
    """, unsafe_allow_html=True)


def show_facts(english_name, title=None):
    """Ülkenin 10 temel bilgisini başlık-değer satırları halinde gösterir."""
    facts = FACTS.get(english_name)
    if not facts:
        st.info("Bu ülke için henüz bilgi eklenmedi.")
        return
    tr_name = COUNTRIES.get(english_name, {}).get("tr", english_name)
    rows = "".join(
        f'<div class="fact"><div class="fact-label">{label}</div>'
        f'<div class="fact-value">{html.escape(facts.get(key, "—"))}</div></div>'
        for key, label in FACT_FIELDS
    )
    st.markdown(f"#### {title or f'📚 {tr_name} hakkında 10 temel bilgi'}")
    st.markdown(f'<div class="facts">{rows}</div>', unsafe_allow_html=True)
    st.caption("Nüfus değerleri yaklaşık ve yuvarlanmış güncel tahminlerdir.")


# ------------------------------------------------------------------ Sayfa ayarları
st.set_page_config(page_title="Bayrak Tanıma", page_icon="🏳️", layout="centered")
st.markdown("""
<style>
.result-card { text-align: center; padding: 20px 14px; border-radius: 16px; margin: 8px 0 16px; }
.result-card .big { font-size: 64px; line-height: 1.1; }
.result-card .title { font-size: 28px; font-weight: 700; margin-top: 6px; }
.result-card .sub { font-size: 15px; opacity: 0.8; margin-top: 6px; }
.result-card.ok { background: rgba(34, 197, 94, 0.12); border: 2px solid rgba(34, 197, 94, 0.5); }
.result-card.unsure { background: rgba(234, 179, 8, 0.12); border: 2px solid rgba(234, 179, 8, 0.5); }
.result-card.noflag { background: rgba(148, 163, 184, 0.14); border: 2px solid rgba(148, 163, 184, 0.5); }
.result-card.info { background: rgba(59, 130, 246, 0.10); border: 2px solid rgba(59, 130, 246, 0.45); }

/* Ana menüdeki iki büyük düğme */
.st-key-menu_recognize button, .st-key-menu_countries button {
  min-height: 110px; border-radius: 18px;
}
.st-key-menu_recognize button p, .st-key-menu_countries button p {
  font-size: 22px; font-weight: 600;
}

/* 10 temel bilgi listesi */
.facts { border: 1px solid rgba(128, 128, 128, 0.25); border-radius: 14px; overflow: hidden; margin-bottom: 6px; }
.fact { display: flex; gap: 14px; padding: 11px 14px; }
.fact:nth-child(odd) { background: rgba(128, 128, 128, 0.07); }
.fact-label { flex: 0 0 38%; font-weight: 600; }
.fact-value { flex: 1; }
@media (max-width: 520px) {
  .fact { flex-direction: column; gap: 2px; }
  .fact-label { flex: none; font-size: 14px; opacity: 0.8; }
}
</style>
""", unsafe_allow_html=True)


# ================================================================== Ana menü
def page_home():
    st.title("🏳️ Bayrak Tanıma")
    st.write("Ne yapmak istersin?")
    st.button("📷  Bayrak Tanıma", key="menu_recognize", width="stretch",
              on_click=go, args=("recognize",))
    st.caption("Bir bayrağın fotoğrafını çek ya da galeriden seç, hangi ülkeye ait olduğunu söyleyeyim.")
    st.write("")
    st.button("🌍  Ülkeler Hakkında Bilgi Al", key="menu_countries", width="stretch",
              on_click=go, args=("countries",))
    st.caption(f"Tanıdığım {len(predictor.class_names)} ülkeden birini seç, "
               "o ülkeye ait 10 temel bilgiyi göstereyim.")


# ================================================================== Bayrak tanıma
def page_recognize():
    back_button()
    st.title("📷 Bayrak Tanıma")
    st.write(f"Bir bayrağın fotoğrafını çek ya da galeriden seç, hangi ülkeye ait olduğunu "
             f"söyleyeyim. **{len(predictor.class_names)} ülkeyi** tanıyabiliyorum.")

    # Üç kaynak: canlı kamera (çerçeveli), galeriden yükleme (kırpmalı) ve hazır örnekler.
    # Yalnızca seçili olan çizilir; böylece kamera, kullanıcı istemeden açılmaz.
    sources = ["📷 Kamera", "🖼️ Galeri", "✨ Örnekler"]
    source = st.segmented_control(
        "Görsel kaynağı", sources, default=sources[0], required=True,
        label_visibility="collapsed", width="stretch",
    )

    image = None
    if source == sources[0]:
        # Çerçeve sayesinde modele sadece bayrak gider, etrafındaki ekran/gökyüzü gitmez
        image = camera_capture()

    elif source == sources[1]:
        uploaded = st.file_uploader(
            "Galeriden bir fotoğraf seç",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            try:
                image = Image.open(uploaded)
                image.load()  # dosyanın gerçekten okunabildiğinden emin ol
                # Telefonlar dikey çekimi pikselleri yan çevirip EXIF'e "döndür" notu yazarak kaydeder.
                # st.image bu notu okumadığı için önizleme yan yatık görünüyordu; burada bir kez
                # düzeltiyoruz, böylece hem önizleme hem model aynı, düz görseli kullanır.
                image = ImageOps.exif_transpose(image)
            except Exception:
                st.error("Bu görsel okunamadı. Lütfen JPG veya PNG formatında başka bir fotoğraf dene.")
                image = None
        if image is not None:
            st.caption("Bayrağın etrafında başka şeyler varsa çerçeveyi sadece bayrağı kapsayacak şekilde daralt.")
            image = crop_selector(image)

    else:
        # Örnek görseller: kullanıcı kendi fotoğrafı olmadan da deneyebilsin.
        # Düğmelerde ülke adı yazmıyor, yoksa cevabı önceden söylemiş oluruz.
        examples = sorted((APP_DIR / "examples").glob("*.png"))
        labels = [f"Örnek {i + 1}" for i in range(len(examples))]
        st.image([str(p) for p in examples], caption=labels, width=72)
        example_choice = st.pills("Denemek için seç", labels, label_visibility="collapsed")
        if example_choice is not None:
            image = Image.open(examples[labels.index(example_choice)])

    if image is not None:
        show_prediction(image)

    with st.expander("Nasıl çalışıyor?"):
        st.markdown(
            f"- Model: **{predictor.info['model_name']}** (transfer learning ile eğitilmiş CNN)\n"
            f"- Girdi: {predictor.size}×{predictor.size} piksel RGB görüntü\n"
            "- Fotoğraf sunucuda yalnızca bellekte işlenir, diske kaydedilmez.\n"
            f"- Modelin güveni %{CONFIDENCE_THRESHOLD * 100:.0f}'nin altındaysa tahmin yerine uyarı gösterilir; "
            f"%{NOT_FLAG_THRESHOLD * 100:.0f}'nin de altındaysa görüntüde bayrak olmadığı söylenir.\n"
            "- Renk kontrolü: Model \"Kolombiya\" dediği halde görüntüde kırmızı yoksa "
            "(ör. ters tutulmuş Ukrayna bayrağı) bayrak bulunamadı denir.\n"
            "- Sınırlılık: Model yalnızca listedeki ülkeleri bilir; başka bir bayrak gösterilirse "
            "en çok benzeyen ülkeyi söyler."
        )


def show_prediction(image):
    t0 = time.perf_counter()
    top5 = predictor.predict(image, top_k=5)
    ms = (time.perf_counter() - t0) * 1000

    # Önce sonuç kartı: telefonda kaydırmadan görünsün
    best_name, best_prob = top5[0]
    # Model bir ülke söylese de o bayrakta olması gereken renk görüntüde yoksa
    # (ör. ters çevrilmiş Ukrayna -> "Kolombiya" ama kırmızı yok) bayrak bulunamadı sayılır.
    no_flag = (best_prob < NOT_FLAG_THRESHOLD
               or predictor.color_mismatch(image, best_name))
    confident = best_prob >= CONFIDENCE_THRESHOLD and not no_flag
    if confident:
        c = COUNTRIES.get(best_name, {})
        st.markdown(f"""
        <div class="result-card ok">
          <div class="big">{flag_emoji(c['iso2']) if c else '🏳️'}</div>
          <div class="title">{c.get('tr', best_name)}</div>
          <div class="sub">%{best_prob * 100:.0f} eminim · {c.get('continent', '')}</div>
        </div>
        """, unsafe_allow_html=True)
    elif no_flag:
        st.markdown("""
        <div class="result-card noflag">
          <div class="big">🚫</div>
          <div class="title">Bayrak bulamadım</div>
          <div class="sub">Bu görüntü tanıdığım bayraklardan hiçbirine benzemiyor.<br>
          Bir bayrak çekiyorsan, bayrağı çerçeveye tam oturtup tekrar dene.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        guesses = ", ".join(display_name(n) for n, _ in top5[:3])
        st.markdown(f"""
        <div class="result-card unsure">
          <div class="big">🤔</div>
          <div class="title">Emin olamadım</div>
          <div class="sub">Bayrağı daha yakından, düz ve iyi ışıkta çekmeyi dene.<br>
          Aklıma gelenler: {guesses}</div>
        </div>
        """, unsafe_allow_html=True)

    # Tahmine güveniyorsak ülke adının hemen altında 10 temel bilgiyi gösteriyoruz.
    # Emin değilsek göstermiyoruz; yanlış ülkenin bilgisi kullanıcıyı yanıltır.
    if confident:
        show_facts(best_name)

    # Altında: küçük önizleme + en olası 5 tahmin (telefonda alt alta dizilir)
    def show_top5():
        for name, prob in top5:
            st.progress(prob, text=f"{display_name(name)} — %{prob * 100:.1f}")
        st.caption(f"⏱️ Tahmin süresi: {ms:.0f} ms")

    with st.expander("Modelin baktığı görsel ve en olası 5 tahmin", expanded=not confident):
        col_img, col_top = st.columns([2, 3])
        with col_img:
            sharp_preview(image, "Modelin baktığı görsel")
        with col_top:
            if no_flag:
                st.markdown("**Yine de en çok neye benzetti?**")
            else:
                st.markdown("**En olası 5 tahmin**")
            show_top5()


# ================================================================== Ülke listesi
def page_countries():
    back_button()
    st.title("🌍 Ülkeler")
    st.write(f"Tanıdığım **{len(predictor.class_names)} ülkeden** birini seç, "
             "10 temel bilgisini göstereyim.")

    query = st.text_input("Ülke ara", placeholder="🔎 Ülke ara… (ör. Japonya)",
                          label_visibility="collapsed")
    q = tr_lower(query.strip())

    by_continent = {}
    for name in predictor.class_names:
        c = COUNTRIES.get(name, {"tr": name, "continent": "Diğer"})
        if q and q not in tr_lower(c["tr"]) and q not in name.lower():
            continue
        by_continent.setdefault(c.get("continent", "Diğer"), []).append(name)

    if not by_continent:
        st.info("Bu isimde bir ülke bulamadım.")
        return

    order = CONTINENT_ORDER + sorted(set(by_continent) - set(CONTINENT_ORDER))
    for cont in order:
        names = by_continent.get(cont)
        if not names:
            continue
        names.sort(key=lambda n: tr_sort_key(COUNTRIES.get(n, {}).get("tr", n)))
        st.markdown(f"**{cont}** ({len(names)})")
        cols = st.columns(2)
        for i, name in enumerate(names):
            cols[i % 2].button(display_name(name), key=f"country_{name}", width="stretch",
                               on_click=go, args=("country", name))


# ================================================================== Ülke detayı
def page_country():
    name = st.session_state.country
    if name not in FACTS:  # beklenmedik durum: listeye geri dön
        go("countries")
        st.rerun()

    col_back, col_home = st.columns(2)
    with col_back:
        back_button("← Ülke listesi", page="countries", key="back_list")
    with col_home:
        back_button("🏠 Ana menü", key="back_home")

    c = COUNTRIES.get(name, {})
    st.markdown(f"""
    <div class="result-card info">
      <div class="big">{flag_emoji(c['iso2']) if c else '🏳️'}</div>
      <div class="title">{c.get('tr', name)}</div>
      <div class="sub">{c.get('continent', '')}</div>
    </div>
    """, unsafe_allow_html=True)
    show_facts(name, title="📚 10 temel bilgi")


# ------------------------------------------------------------------ Yönlendirme
PAGES = {
    "home": page_home,
    "recognize": page_recognize,
    "countries": page_countries,
    "country": page_country,
}
PAGES.get(st.session_state.page, page_home)()
