"""Crops and sizes the pictures rendered by make_models.py, and lists them for the app.

    python3 scripts/trim_models.py RENDER_DIR      (run from app/, needs Pillow)

RENDER_DIR holds the still models and a folder move/ with the pictures of the loops. Writes
assets/models/*.png, assets/films/*.png, and models.js with the shape (width / height) of each.
"""
import glob
import os
import sys

from PIL import Image

from films import film

SRC, LONGEST = sys.argv[1].rstrip("/"), 224
os.makedirs("assets/models", exist_ok=True)
os.makedirs("assets/films", exist_ok=True)
for path in sorted(glob.glob(f"{SRC}/*.png")):
    picture = Image.open(path).convert("RGBA")
    picture = picture.crop(picture.getchannel("A").point(lambda v: 255 if v > 12 else 0).getbbox())
    small = LONGEST / max(picture.size)
    picture.resize((round(picture.width * small), round(picture.height * small)), Image.LANCZOS).quantize(128).save(f"assets/models/{os.path.basename(path)}", optimize=True)
for path in sorted(glob.glob(f"{SRC}/move/*-00.png")):
    name = os.path.basename(path)[:-7]
    film(f"{SRC}/move", name).quantize(160).save(f"assets/films/{name}.png", optimize=True)

names = lambda folder: sorted(os.path.basename(p)[:-4] for p in glob.glob(f"assets/{folder}/*.png"))
with open("models.js", "w") as out:
    out.write("// Written by scripts/trim_models.py: every model of the stage with its shape (width / height), and the loops.\n")
    out.write("export const MODELS = {\n")
    for folder in ("models", "chess"):       # the pieces of the chess lesson are used too
        for name in names(folder):
            w, h = Image.open(f"assets/{folder}/{name}.png").size
            out.write(f"  {name}: [require('./assets/{folder}/{name}.png'), {w / h:.3f}],\n")
    out.write("};\nexport const LOOPS = {\n")
    for folder in ("films", "props"):        # and the props
        for name in names(folder):
            out.write(f"  {name}: require('./assets/{folder}/{name}.png'),\n")
    out.write("};\n")
print(len(names("models")), "models,", len(names("films")), "loops")
