"""Puts the pictures of each film of the stage on one sheet, and lists the films for the app.

    python3 scripts/trim_films.py RENDER_DIR      (run from app/, needs Pillow)

RENDER_DIR holds NAME-00.png and on, from make_films.py. Writes assets/films/NAME.webp, with the
pictures in rows of 6, cropped to what is ever drawn, and films.js with the shape and length of each.
"""
import glob
import json
import os
import sys

from PIL import Image

SRC, LONGEST, ACROSS, LIST = sys.argv[1].rstrip("/"), 320, 6, "scripts/films.json"
os.makedirs("assets/films", exist_ok=True)
known = json.load(open(LIST)) if os.path.exists(LIST) else {}
for path in sorted(glob.glob(f"{SRC}/*-00.png")):
    name = os.path.basename(path)[:-7]
    frames = [Image.open(p).convert("RGBA") for p in sorted(glob.glob(f"{SRC}/{name}-[0-9][0-9].png"))]
    boxes = [f.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox() for f in frames]
    left, top = (min(b[i] for b in boxes) - 2 for i in (0, 1))
    right, low = (max(b[i] for b in boxes) + 2 for i in (2, 3))
    small = LONGEST / max(right - left, low - top)
    w, h = round((right - left) * small), round((low - top) * small)
    sheet = Image.new("RGBA", (ACROSS * w, -(-len(frames) // ACROSS) * h), (0, 0, 0, 0))
    for k, f in enumerate(frames):
        sheet.paste(f.crop((left, top, right, low)).resize((w, h), Image.LANCZOS), (k % ACROSS * w, k // ACROSS * h))
    sheet.save(f"assets/films/{name}.webp", quality=62, alpha_quality=72, method=4)
    known[name] = [round(w / h, 3), len(frames)]
with open(LIST, "w") as out:
    json.dump(dict(sorted(known.items())), out)
with open("films.js", "w") as out:
    out.write("// Written by scripts/trim_films.py: every film of the stage with its shape (width / height) and its number of pictures.\nexport const REELS = {\n")
    for name, (shape, frames) in sorted(known.items()):
        out.write(f"  {name}: [require('./assets/films/{name}.webp'), {shape}, {frames}],\n")
    out.write("};\n")
print(len(known), "films")
