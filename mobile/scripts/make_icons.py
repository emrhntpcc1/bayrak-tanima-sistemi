"""
Uygulama simgelerini üretir: PWA simgeleri (www/icons) ve Android başlatıcı simgeleri ile
açılış ekranı görselleri (android/app/src/main/res). Tasarım: kırmızı zemin üzerinde
direğe asılı beyaz bir bayrak ve büyüteç.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python mobile\\scripts\\make_icons.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw

MOBILE = Path(__file__).resolve().parent.parent
RES = MOBILE / "android" / "app" / "src" / "main" / "res"
RED = (214, 40, 40)
WHITE = (255, 255, 255)
SS = 4  # kenarlar yumuşak olsun diye büyük çizip küçültüyoruz


def draw_symbol(d, cx, cy, s):
    """(cx, cy) merkezli, s boyutlu alana bayrak + büyüteç çizer."""
    u = s / 100
    # Direk
    d.rounded_rectangle([cx - 34 * u, cy - 40 * u, cx - 28 * u, cy + 44 * u], radius=3 * u, fill=WHITE)
    # Dalgalı bayrak: üst ve alt kenarı hafif kavisli bir çokgen
    top, bottom = [], []
    for i in range(41):
        t = i / 40
        x = cx - 28 * u + t * 62 * u
        wave = 5 * u * math.sin(t * 6.283)
        top.append((x, cy - 38 * u + wave))
        bottom.append((x, cy + 2 * u + wave))
    d.polygon(top + bottom[::-1], fill=WHITE)
    # Büyüteç (sağ alt)
    r = 15 * u
    mx, my = cx + 22 * u, cy + 20 * u
    d.ellipse([mx - r, my - r, mx + r, my + r], outline=WHITE, width=int(6 * u))
    d.line([mx + r * 0.7, my + r * 0.7, mx + r * 1.7, my + r * 1.7], fill=WHITE, width=int(8 * u))


def full_icon(size, radius_ratio=0.0, scale=0.78):
    """Kırmızı zeminli tam simge. radius_ratio>0 ise köşeler yuvarlatılır (0.5 = daire)."""
    big = size * SS
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if radius_ratio:
        d.rounded_rectangle([0, 0, big - 1, big - 1], radius=int(big * radius_ratio), fill=RED)
    else:
        d.rectangle([0, 0, big, big], fill=RED)
    draw_symbol(d, big / 2, big / 2, big * scale)
    return img.resize((size, size), Image.LANCZOS)


def foreground(size):
    """Uyarlanabilir simgenin ön katmanı: saydam zemin, sembol güvenli alanın (%66) içinde."""
    big = size * SS
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw_symbol(ImageDraw.Draw(img), big / 2, big / 2, big * 0.55)
    return img.resize((size, size), Image.LANCZOS)


def splash(w, h):
    img = Image.new("RGB", (w * 2, h * 2), RED)
    s = min(w, h) * 2 * 0.35
    draw_symbol(ImageDraw.Draw(img), w, h, s)
    return img.resize((w, h), Image.LANCZOS)


def main():
    icons = MOBILE / "www" / "icons"
    icons.mkdir(parents=True, exist_ok=True)
    full_icon(192, 0.22).save(icons / "icon-192.png")
    full_icon(512, 0.22).save(icons / "icon-512.png")
    full_icon(512, 0, scale=0.6).save(icons / "icon-maskable-512.png")  # PWA "maskable": tam kare
    full_icon(180, 0).convert("RGB").save(icons / "apple-touch-icon.png")

    if not RES.exists():
        print("Android projesi yok, yalnızca PWA simgeleri üretildi.")
        return
    for density, legacy in {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}.items():
        folder = RES / f"mipmap-{density}"
        full_icon(legacy, 0.18).save(folder / "ic_launcher.png")
        full_icon(legacy, 0.5).save(folder / "ic_launcher_round.png")
        foreground(legacy * 108 // 48).save(folder / "ic_launcher_foreground.png")
    (RES / "values" / "ic_launcher_background.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<resources>\n'
        '    <color name="ic_launcher_background">#D62828</color>\n</resources>\n', encoding="utf-8")
    # Açılış ekranı (Capacitor'ın varsayılan logosunun yerine)
    for folder in RES.glob("drawable*"):
        f = folder / "splash.png"
        if f.exists():
            w, h = Image.open(f).size
            splash(w, h).save(f)
    print("Simgeler üretildi.")


if __name__ == "__main__":
    main()
