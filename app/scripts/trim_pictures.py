"""Crops and sizes the lesson pictures rendered in Blender.

    python3 scripts/trim_pictures.py RENDER_DIR      (run from app/, needs Pillow)

RENDER_DIR holds the pictures made by make_pictures.py.
Writes assets/lessons/*.png (300 px),
assets/icons/*.png (96 px) and assets/badges/*.png (200 px). The app icon comes from make_app_icon.py.
"""
import glob
import os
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


for path in sorted(glob.glob(SRC + "*.png")):
    name = os.path.basename(path)[:-4]
    if name.startswith("icon_"):  # a small picture for a tab or a button
        trimmed(name, 96, pad=0.02).quantize(96).save(f"assets/icons/{name[5:]}.png", optimize=True)
    elif name.startswith("badge_"):
        trimmed(name, 200, pad=0.02).quantize(128).save(f"assets/badges/{name[6:]}.png", optimize=True)
    else:
        trimmed(name, 300).quantize(192).save(f"assets/lessons/{name}.png", optimize=True)
print("pictures written")
