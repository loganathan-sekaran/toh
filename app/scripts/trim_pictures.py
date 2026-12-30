"""Crops and sizes the pictures rendered in Blender by make_pictures.py.

    python3 scripts/trim_pictures.py RENDER_DIR      (run from app/, needs Pillow)

RENDER_DIR holds the still pictures (icon_*, badge_*) and a folder move/ with the moving ones.
Writes assets/icons/*.png (96 px), assets/badges/*.png (200 px), and for everything that moves a
film in assets/props/ and its first picture, for where it stands still, in assets/stills/.
The app icon and Professor Pico come from make_app_icon.py.
"""
import glob
import os
import sys

from PIL import Image

from films import SIDE, film

SRC = sys.argv[1].rstrip("/") + "/"
# The picture that each loop starts from and comes to rest on, where that is not number 0.
FIRST = {"chest": 12, "mix": 12, "hanoi": 12, "river": 9, "line": 12, "clusters": 12, "squeeze": 6, "meanings": 12, "maze": 8, "gan": 12, "diffusion": 12, "tokens": 12, "nextword": 12, "rag": 12, "agent": 20, "digits": 3}


def trimmed(name, size, pad=0.02):
    """The picture cropped to what is drawn, centred on a transparent square."""
    picture = Image.open(SRC + name + ".png").convert("RGBA")
    picture = picture.crop(picture.getbbox())
    side = int(max(picture.size) * (1 + 2 * pad))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2), picture)
    return canvas.resize((size, size), Image.LANCZOS)


for path in sorted(glob.glob(SRC + "*.png")):
    name = os.path.basename(path)[:-4]
    if name.startswith("icon_"):
        # the counters at the top are also shown large, in a celebration
        trimmed(name, 192 if name[5:] in ("streak", "points") else 96).quantize(96).save(f"assets/icons/{name[5:]}.png", optimize=True)
    elif name.startswith("badge_"):
        trimmed(name, 200).quantize(128).save(f"assets/badges/{name[6:]}.png", optimize=True)
# The chess pieces keep their sizes against each other, and all stand on the same line.
pieces = {os.path.basename(p)[6:-4]: Image.open(p).convert("RGBA") for p in glob.glob(SRC + "piece_*.png")}
if pieces:
    os.makedirs("assets/chess", exist_ok=True)
    boxes = [p.getbbox() for p in pieces.values()]
    left, top, right, bottom = (pick(b[i] for b in boxes) for i, pick in enumerate((min, min, max, max)))
    half = (bottom - top) / 2 + 2
    middle, line = (left + right) / 2, (top + bottom) / 2
    for name, p in pieces.items():
        p.crop(tuple(round(v) for v in (middle - half, line - half, middle + half, line + half))).resize((112, 112), Image.LANCZOS).quantize(96).save(f"assets/chess/{name}.png", optimize=True)
for folder in ("assets/props", "assets/stills"):
    os.makedirs(folder, exist_ok=True)
for path in sorted(glob.glob(SRC + "move/*-00.png")):
    name = os.path.basename(path)[:-7]
    sheet = film(SRC + "move", name, FIRST.get(name, 0))
    sheet.quantize(160).save(f"assets/props/{name}.png", optimize=True)
    sheet.crop((0, 0, SIDE, SIDE)).quantize(160).save(f"assets/stills/{name}.png", optimize=True)
print("pictures written")
