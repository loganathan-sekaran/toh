"""Turns rendered pictures into sprite sheets, or into one contact sheet to look at. Needs Pillow.

    python3 sheet.py RENDER_DIR DEST_DIR            NAME-00.png and on become DEST_DIR/NAME.webp and films.json
    python3 sheet.py --contact RENDER_DIR FILE.png  a few pictures of every film, one film in a row
"""
import glob
import json
import os
import sys

from PIL import Image

ACROSS, LONGEST = 6, 320


def pictures(folder):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*-[0-9][0-9].png"))):
        out.setdefault(os.path.basename(path)[:-7], []).append(path)
    return out


def contact(folder, dest, columns=6, side=260):
    films = pictures(folder)
    sheet = Image.new("RGB", (side * columns, side * len(films)), "#f7fbfb")
    for r, paths in enumerate(films.values()):
        for c, path in enumerate(paths[::max(1, len(paths) // columns)][:columns]):
            picture = Image.open(path).convert("RGBA").resize((side, side))
            sheet.paste(picture, (side * c, side * r), picture)
    sheet.save(dest)
    print(", ".join(films))


def sheets(folder, dest):
    os.makedirs(dest, exist_ok=True)
    listed = os.path.join(dest, "films.json")
    known = json.load(open(listed)) if os.path.exists(listed) else {}
    for name, paths in pictures(folder).items():
        frames = [Image.open(p).convert("RGBA") for p in paths]
        boxes = [b for b in (f.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox() for f in frames) if b]
        left, top, right, low = min(b[0] for b in boxes) - 2, min(b[1] for b in boxes) - 2, max(b[2] for b in boxes) + 2, max(b[3] for b in boxes) + 2
        edge = {side for side, at, end in (("left", left, 0), ("top", top, 0)) if at < end} | {side for side, at, end in (("right", right, frames[0].width), ("bottom", low, frames[0].height)) if at > end}
        if edge:
            print(f"{name}: something is cut off at the {' and '.join(sorted(edge))}")
        small = LONGEST / max(right - left, low - top)
        w, h = round((right - left) * small), round((low - top) * small)
        sheet = Image.new("RGBA", (ACROSS * w, -(-len(frames) // ACROSS) * h), (0, 0, 0, 0))
        for k, f in enumerate(frames):
            sheet.paste(f.crop((left, top, right, low)).resize((w, h), Image.LANCZOS), (k % ACROSS * w, k // ACROSS * h))
        sheet.save(os.path.join(dest, f"{name}.webp"), quality=62, alpha_quality=72, method=4)
        known[name] = {"shape": round(w / h, 3), "pictures": len(frames), "across": ACROSS}
    json.dump(dict(sorted(known.items())), open(listed, "w"), indent=1)
    print(len(known), "films in", listed)


if __name__ == "__main__":
    if sys.argv[1] == "--contact":
        contact(sys.argv[2], sys.argv[3])
    else:
        sheets(sys.argv[1], sys.argv[2])
