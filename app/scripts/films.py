"""Puts the pictures of a moving loop on one sheet, as the app plays them (see Mascot.js)."""
import os

from PIL import Image

ACROSS, DOWN, SIDE = 6, 4, 200  # 24 pictures in rows of 6, each SIDE pixels


def film(folder, name, first=0):
    """The pictures NAME-00.png and on, starting with number `first`, on a sheet. All are cropped
    to one square around everything that is ever drawn, so nothing jumps."""
    n = ACROSS * DOWN
    frames = [Image.open(os.path.join(folder, f"{name}-{(k + first) % n:02d}.png")).convert("RGBA") for k in range(n)]
    boxes = [f.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox() for f in frames]
    left, top, right, low = (f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max)))
    side, middle, base = max(right - left, low - top) + 4, (left + right) / 2, low + 2
    square = tuple(round(v) for v in (middle - side / 2, base - side, middle + side / 2, base))
    sheet = Image.new("RGBA", (ACROSS * SIDE, DOWN * SIDE), (0, 0, 0, 0))
    for k, f in enumerate(frames):
        sheet.paste(f.crop(square).resize((SIDE, SIDE), Image.LANCZOS), (k % ACROSS * SIDE, k // ACROSS * SIDE))
    return sheet
