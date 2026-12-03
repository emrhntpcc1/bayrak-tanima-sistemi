"""
Bayrak Tanıma - Streamlit uygulaması
====================================
Kullanıcı bir bayrak fotoğrafı çeker veya galeriden seçer; model hangi ülkeye
ait olduğunu tahmin eder.

Streamlit, web arayüzünü Python ile yazmamızı sağlar. Kod yukarıdan aşağıya
düz bir betik gibi çalışır; kullanıcı bir şey yaptığında (ör. fotoğraf yükleyince)
betik baştan tekrar çalışır ve ekran güncellenir.

Görsel üç yoldan gelir: çerçeveli canlı kamera, galeriden yükleme (kırpma çerçeveli)
ve hazır örnekler. Çerçeveler modelin sadece bayrağı görmesini sağlar (flag_capture.py).

Model sunucu tarafında ONNX Runtime ile çalışır (onnx_predictor.py).

Yerelde çalıştırma (proje klasöründen):
    .venv\\Scripts\\streamlit run app\\streamlit_app.py
"""

import base64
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
.result-card.noflag { background: rgba(148, 163, 184, 0.14); border: 2px solid rgba(148, 163, 184, 0.5); }
</style>
""", unsafe_allow_html=True)

st.title("🏳️ Bayrak Tanıma")
st.write(f"Bir bayrağın fotoğrafını çek ya da galeriden seç, hangi ülkeye ait olduğunu "
         f"söyleyeyim. **{len(predictor.class_names)} ülkeyi** tanıyabiliyorum.")

# ------------------------------------------------------------ Görsel alma
# Üç kaynak: canlı kamera (çerçeveli), galeriden yükleme (kırpmalı) ve hazır örnekler.
# Yalnızca seçili olan çizilir; böylece kamera, kullanıcı istemeden açılmaz.
SOURCES = ["📷 Kamera", "🖼️ Galeri", "✨ Örnekler"]
source = st.segmented_control(
    "Görsel kaynağı", SOURCES, default=SOURCES[0], required=True,
    label_visibility="collapsed", width="stretch",
)

image = None
if source == SOURCES[0]:
    # Çerçeve sayesinde modele sadece bayrak gider, etrafındaki ekran/gökyüzü gitmez
    image = camera_capture()

elif source == SOURCES[1]:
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
    elif best_prob < NOT_FLAG_THRESHOLD:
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

    # Altında: küçük önizleme + en olası 5 tahmin (telefonda alt alta dizilir)
    col_img, col_top = st.columns([2, 3])
    with col_img:
        sharp_preview(image, "Modelin baktığı görsel")
    with col_top:
        def show_top5():
            for name, prob in top5:
                st.progress(prob, text=f"{display_name(name)} — %{prob * 100:.1f}")
            st.caption(f"⏱️ Tahmin süresi: {ms:.0f} ms")

        if best_prob < NOT_FLAG_THRESHOLD:
            # Bayrak yoksa ülke listesi yanıltıcı olur; merak edene kapalı kutuda gösteriyoruz
            with st.expander("Yine de en çok neye benzetti?"):
                show_top5()
        else:
            st.markdown("**En olası 5 tahmin**")
            show_top5()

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
        f"- Modelin güveni %{CONFIDENCE_THRESHOLD * 100:.0f}'nin altındaysa tahmin yerine uyarı gösterilir; "
        f"%{NOT_FLAG_THRESHOLD * 100:.0f}'nin de altındaysa görüntüde bayrak olmadığı söylenir.\n"
        "- Sınırlılık: Model yalnızca listedeki ülkeleri bilir; başka bir bayrak gösterilirse "
        "en çok benzeyen ülkeyi söyler."
    )
