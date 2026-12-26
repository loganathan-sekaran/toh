"""Crops and sizes the lesson pictures rendered in Blender.

    python3 scripts/trim_pictures.py RENDER_DIR      (run from app/, needs Pillow)

RENDER_DIR holds basics.png, hanoi.png, river.png and digits.png from make_pictures.py.
Writes assets/lessons/*.png (320 px). The app icon comes from make_app_icon.py.
"""
import sys

from PIL import Image

SRC = sys.argv[1].rstrip("/") + "/"


def trimmed(name, size, pad=0.06):
    """The picture cropped to what is drawn, centred on a transparent square."""
    picture = Image.open(SRC + name + ".png").convert("RGBA")
    picture = picture.crop(picture.getbbox())
    side = int(max(picture.size) * (1 + 2 * pad))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2), picture)
    return canvas.resize((size, size), Image.LANCZOS)


for name in ("basics", "hanoi", "river", "digits"):
    trimmed(name, 320).save(f"assets/lessons/{name}.png", optimize=True)
print("pictures written")
