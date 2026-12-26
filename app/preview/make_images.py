"""The pictures for the page "Professor Pico in motion" (index.html beside this file).

    python3 preview/make_images.py RENDER_DIR OUT_DIR      (run from app/, needs Pillow)

RENDER_DIR holds NAME-00.png to NAME-23.png of each pose, from
`scripts/make_professor.py -- RENDER_DIR --moving`. The props are taken from assets/props/.
OUT_DIR then holds all the page needs, index.html included.
"""
import glob
import os
import shutil
import sys

from PIL import Image

SRC, OUT, SIDE = sys.argv[1], sys.argv[2], 360
os.makedirs(OUT, exist_ok=True)
for pose in "point wave read close look think idea oops build cap note".split():
    film = [Image.open(f"{SRC}/{pose}-{k:02d}.png").convert("RGBA") for k in range(24)]
    boxes = [f.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox() for f in film]
    left, top, right, bottom = (pick(b[i] for b in boxes) for i, pick in enumerate((min, min, max, max)))
    side, middle = max(right - left, bottom - top) + 6, (left + right) / 2
    crop = tuple(round(v) for v in (middle - side / 2, bottom + 3 - side, middle + side / 2, bottom + 3))
    sheet = Image.new("RGBA", (6 * SIDE, 4 * SIDE))
    for k, picture in enumerate(film):
        sheet.paste(picture.crop(crop).resize((SIDE, SIDE), Image.LANCZOS), (k % 6 * SIDE, k // 6 * SIDE))
    sheet.save(f"{OUT}/{pose}.webp", quality=84, method=5)
for path in glob.glob("assets/props/*.png"):
    Image.open(path).convert("RGBA").save(f"{OUT}/prop-{os.path.basename(path)[:-4]}.webp", quality=84, method=5)
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), OUT)
print("page written to", OUT)
