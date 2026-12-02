"""
Bayrak Tanıma - Streamlit uygulaması
====================================
Kullanıcı bir bayrak fotoğrafı çeker veya galeriden seçer; model hangi ülkeye
ait olduğunu tahmin eder.

Streamlit, web arayüzünü Python ile yazmamızı sağlar. Kod yukarıdan aşağıya
düz bir betik gibi çalışır; kullanıcı bir şey yaptığında (ör. fotoğraf yükleyince)
betik baştan tekrar çalışır ve ekran güncellenir.

Telefonda: Yükleme alanına dokununca iOS/Android kendi menüsünü açar
("Fotoğraf Çek" veya "Fotoğraf Arşivi"), yani kamera ve galeri birlikte desteklenir.

Model sunucu tarafında ONNX Runtime ile çalışır (onnx_predictor.py).

Yerelde çalıştırma (proje klasöründen):
    .venv\\Scripts\\streamlit run app\\streamlit_app.py
"""

import json
import time
from pathlib import Path

import streamlit as st
from PIL import Image

from onnx_predictor import FlagPredictor

APP_DIR = Path(__file__).resolve().parent

# Modelin en yüksek olasılığı bu değerin altındaysa "emin değilim" deriz.
# Test kümesinde yanlış tahminlerin çoğu %35'in altında güvenle yapıldı
# (results/<model>/confidence_hist.png); %50 bu hataların çoğunu kullanıcıdan gizler.
CONFIDENCE_THRESHOLD = 0.50


# st.cache_resource: Model her etkileşimde değil, sunucu açılırken yalnızca bir kez yüklenir
@st.cache_resource
def load_predictor():
    return FlagPredictor(APP_DIR / "model")


@st.cache_data
def load_countries():
    with open(APP_DIR / "countries.json", encoding="utf-8") as f:
        return json.load(f)


predictor = load_predictor()
COUNTRIES = load_countries()


def flag_emoji(iso2):
    """'TR' -> 🇹🇷  (Unicode'da bayrak emojisi iki 'bölge harfi'nden oluşur)"""
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in iso2.upper())


def display_name(english_name):
    """Modelin İngilizce sınıf adını ekranda gösterilecek Türkçe ada çevirir."""
    c = COUNTRIES.get(english_name)
    if c is None:  # countries.json'da yoksa İngilizce adı göster
        return english_name
    return f"{flag_emoji(c['iso2'])} {c['tr']}"


# ------------------------------------------------------------------ Sayfa
st.set_page_config(page_title="Bayrak Tanıma", page_icon="🏳️", layout="centered")
st.markdown("""
<style>
.result-card { text-align: center; padding: 20px 14px; border-radius: 16px; margin: 8px 0 16px; }
.result-card .big { font-size: 64px; line-height: 1.1; }
.result-card .title { font-size: 28px; font-weight: 700; margin-top: 6px; }
.result-card .sub { font-size: 15px; opacity: 0.8; margin-top: 6px; }
.result-card.ok { background: rgba(34, 197, 94, 0.12); border: 2px solid rgba(34, 197, 94, 0.5); }
.result-card.unsure { background: rgba(234, 179, 8, 0.12); border: 2px solid rgba(234, 179, 8, 0.5); }
</style>
""", unsafe_allow_html=True)

st.title("🏳️ Bayrak Tanıma")
st.write(f"Bir bayrağın fotoğrafını çek ya da galeriden seç, hangi ülkeye ait olduğunu "
         f"söyleyeyim. **{len(predictor.class_names)} ülkeyi** tanıyabiliyorum.")

# ------------------------------------------------------------ Görsel alma
uploaded = st.file_uploader(
    "📷 Fotoğraf çek veya galeriden seç",
    type=["jpg", "jpeg", "png", "webp"],
    help="Telefonda dokununca kamera ve fotoğraf arşivi seçenekleri çıkar.",
)

# Örnek görseller: kullanıcı kendi fotoğrafı olmadan da deneyebilsin
examples = sorted((APP_DIR / "examples").glob("*.png"))
example_choice = None
with st.expander("Fotoğrafın yok mu? Örnek bir görselle dene"):
    # Küçük resimler tek satırda; altında numaralı seçim düğmeleri.
    # Düğmelerde ülke adı yazmıyor, yoksa cevabı önceden söylemiş oluruz.
    labels = [f"Örnek {i + 1}" for i in range(len(examples))]
    st.image([str(p) for p in examples], caption=labels, width=72)
    example_choice = st.pills("Denemek için seç", labels, label_visibility="collapsed")

# Kullanıcının kendi yüklediği fotoğraf, örnekten önceliklidir
image = None
if uploaded is not None:
    try:
        image = Image.open(uploaded)
        image.load()  # dosyanın gerçekten okunabildiğinden emin ol
    except Exception:
        st.error("Bu görsel okunamadı. Lütfen JPG veya PNG formatında başka bir fotoğraf dene.")
elif example_choice is not None:
    image = Image.open(examples[labels.index(example_choice)])

# ---------------------------------------------------------------- Tahmin
if image is not None:
    t0 = time.perf_counter()
    top5 = predictor.predict(image, top_k=5)
    ms = (time.perf_counter() - t0) * 1000

    # Önce sonuç kartı: telefonda kaydırmadan görünsün
    best_name, best_prob = top5[0]
    if best_prob >= CONFIDENCE_THRESHOLD:
        c = COUNTRIES.get(best_name, {})
        st.markdown(f"""
        <div class="result-card ok">
          <div class="big">{flag_emoji(c['iso2']) if c else '🏳️'}</div>
          <div class="title">{c.get('tr', best_name)}</div>
          <div class="sub">%{best_prob * 100:.0f} eminim · {c.get('continent', '')}</div>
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

    # Altında: küçük önizleme + en olası 5 tahmin (telefonda alt alta dizilir)
    col_img, col_top = st.columns([2, 3])
    col_img.image(image, caption="Yüklenen görsel", width=220)
    with col_top:
        st.markdown("**En olası 5 tahmin**")
        for name, prob in top5:
            st.progress(prob, text=f"{display_name(name)} — %{prob * 100:.1f}")
        st.caption(f"⏱️ Tahmin süresi: {ms:.0f} ms")

# ------------------------------------------------------------- Bilgi
with st.expander("Hangi ülkeleri tanıyabilirim?"):
    by_continent = {}
    for name in predictor.class_names:
        cont = COUNTRIES.get(name, {}).get("continent", "Diğer")
        by_continent.setdefault(cont, []).append(display_name(name))
    for cont, names in sorted(by_continent.items()):
        names.sort(key=lambda s: s.split(" ", 1)[-1])
        st.markdown(f"**{cont}** ({len(names)}): " + ", ".join(names))

with st.expander("Nasıl çalışıyor?"):
    st.markdown(
        f"- Model: **{predictor.info['model_name']}** (transfer learning ile eğitilmiş CNN)\n"
        f"- Girdi: {predictor.size}×{predictor.size} piksel RGB görüntü\n"
        "- Fotoğraf sunucuda yalnızca bellekte işlenir, diske kaydedilmez.\n"
        f"- Modelin güveni %{CONFIDENCE_THRESHOLD * 100:.0f}'nin altındaysa tahmin yerine uyarı gösterilir.\n"
        "- Sınırlılık: Model yalnızca listedeki ülkeleri bilir; başka bir bayrak gösterilirse "
        "en çok benzeyen ülkeyi söyler."
    )
