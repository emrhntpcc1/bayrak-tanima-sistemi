"""
Bayrak yakalama bileşeni (Python tarafı)
=======================================
Modelin sadece bayrağı görmesi için iki araç:

- camera_capture(): Sayfada arka kamerayı açar, üstünde bir çerçeve gösterir.
  Kullanıcı bayrağı çerçeveye oturtup "Çek" der; yalnızca çerçevenin içi döner.
- crop_selector(): Yüklenen fotoğrafın üstünde sürüklenebilir bir çerçeve gösterir;
  seçilen bölge tam çözünürlüklü görselden kırpılarak döner.

Böylece bayrağın etrafındaki ekran kenarları, gökyüzü veya tarayıcı arayüzü
modele gitmez (bu alanlar modeli yanıltıyordu, ör. siyah kenar → Belçika).

Arayüz kodu components/ klasöründeki JS ve CSS dosyalarındadır
(Streamlit'in st.components.v2 API'si; iframe kullanmadığı için kamera izni sorunsuz alınır).
"""

import base64
import hashlib
import io
from pathlib import Path

import streamlit as st
from PIL import Image

_DIR = Path(__file__).resolve().parent / "components"

_component = st.components.v2.component(
    "flag_capture",
    html='<div class="fc-root"></div>',
    css=(_DIR / "flag_capture.css").read_text(encoding="utf-8"),
    js=(_DIR / "flag_capture.js").read_text(encoding="utf-8"),
)

# Kırpma ekranına gönderilen önizlemenin en uzun kenarı (piksel).
# Kırpma koordinatları oran olarak döndüğü için asıl kırpma tam çözünürlükte yapılır.
_PREVIEW_MAX = 1280


def _decode_data_url(data_url):
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def camera_capture(key="camera"):
    """Çerçeveli kamera. Çekilmiş bir kare varsa PIL görseli, yoksa None döner."""
    result = _component(key=key, data={"mode": "camera"}, on_photo_change=lambda: None)
    photo = result.photo
    if not photo:
        return None
    return _decode_data_url(photo["src"])


def crop_selector(image, key="crop"):
    """
    Görselin üstünde kırpma çerçevesi gösterir ve seçilen bölgeyi döndürür.
    Kullanıcı henüz çerçeveye dokunmadıysa görselin tamamı döner.
    """
    image = image.convert("RGB")
    preview = image.copy()
    preview.thumbnail((_PREVIEW_MAX, _PREVIEW_MAX))
    buf = io.BytesIO()
    preview.save(buf, "JPEG", quality=85)
    raw = buf.getvalue()
    # Görsel değişince çerçeve sıfırlansın diye her görsele ayrı bir kimlik veriyoruz
    img_id = hashlib.md5(raw).hexdigest()[:12]

    full_key = f"{key}_{img_id}"
    # Sayfa yeniden çizilirse (ör. sekme değişimi) önceki seçim kaybolmasın
    prev_state = st.session_state.get(full_key)
    try:
        previous = prev_state["rect"] if prev_state is not None else None
    except (KeyError, TypeError, AttributeError):
        previous = None
    result = _component(
        key=full_key,
        data={
            "mode": "crop",
            "id": img_id,
            "src": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
            "rect": previous,
        },
        on_rect_change=lambda: None,
    )
    rect = result.rect
    if not rect:
        return image
    w, h = image.size
    box = (
        round(rect["x"] * w),
        round(rect["y"] * h),
        round((rect["x"] + rect["w"]) * w),
        round((rect["y"] + rect["h"]) * h),
    )
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:  # anlamsız küçük seçim
        return image
    return image.crop(box)
