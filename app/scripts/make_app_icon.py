"""Makes the app icon files and the mascot pictures from the renders of make_professor.py.

    python3 scripts/make_app_icon.py RENDER_DIR [option]      (run from app/, needs Pillow)

RENDER_DIR holds two folders: still/ (one picture of each pose) and move/ (made with --moving).
`option` is one of the names in OPTIONS. Writes the icon files in assets/ and the mascot
pictures used inside the app in assets/mascot/.
"""
import os
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter

SRC = sys.argv[1]
S = 1024
OPTIONS = {  # pose, top colour, bottom colour, share of the icon the mascot fills, shift down
    "pointer": ("point", "#5b3fd6", "#1d1160", 0.86, 0.03),
    "cap": ("cap", "#9a86ff", "#4a2fc4", 0.90, 0.03),
    "idea": ("idea", "#3f78ff", "#142c86", 0.84, 0.03),
    "closeup": ("close", "#ff9a8b", "#e0457b", 0.98, 0.10),
    "storyteller": ("read", "#3f8cff", "#1c3f9e", 0.82, 0.03),
}
POSES = ("point", "wave", "read", "close", "look", "think", "idea", "oops", "build", "cap", "note")
ACROSS, DOWN, SIDE = 6, 4, 200  # a film: 24 pictures in rows of 6, each SIDE pixels
WHITE, BLACK, CLEAR = (255, 255, 255, 255), (0, 0, 0, 255), (0, 0, 0, 0)


def rgb(code):
    return tuple(int(code[i:i + 2], 16) for i in (1, 3, 5))


def mascot(name, side):
    """The render cropped to what is drawn, scaled so its longer side is `side`."""
    picture = Image.open(os.path.join(SRC, "still", name + ".png")).convert("RGBA")
    picture = picture.crop(picture.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox())
    k = side / max(picture.size)
    return picture.resize((round(picture.width * k), round(picture.height * k)), Image.LANCZOS)


def centred(picture, down=0, size=S):
    canvas = Image.new("RGBA", (size, size), CLEAR)
    canvas.alpha_composite(picture, ((size - picture.width) // 2, (size - picture.height) // 2 + down))
    return canvas


def background(top, bottom):
    """A vertical blend with a soft light behind the mascot."""
    blend = Image.linear_gradient("L").resize((S, S))
    base = Image.composite(Image.new("RGB", (S, S), rgb(bottom)), Image.new("RGB", (S, S), rgb(top)), blend).convert("RGBA")
    glow = Image.new("L", (S, S), 0)
    ImageDraw.Draw(glow).ellipse((S * .14, S * .14, S * .86, S * .86), fill=105)
    base.paste(WHITE, (0, 0, S, S), glow.filter(ImageFilter.GaussianBlur(110)))
    return base


def full_icon(name, top, bottom, fill, shift):
    """Background, shadow, mascot, and a curved shine over the top."""
    icon, layer = background(top, bottom), centred(mascot(name, round(S * fill)), down=round(S * shift))
    shadow = layer.transform((S, S), Image.AFFINE, (1, 0, 0, 0, 1, -26)).getchannel("A").filter(ImageFilter.GaussianBlur(26)).point(lambda v: round(v * .34))
    icon.paste(BLACK, (0, 0, S, S), shadow)
    icon.alpha_composite(layer)
    shine = Image.new("L", (S, S), 0)
    ImageDraw.Draw(shine).ellipse((-S * .35, -S * 1.02, S * 1.35, S * .36), fill=255)
    fade = Image.linear_gradient("L").resize((S, S)).point(lambda v: max(0, 62 - round(v * .35)))
    icon.paste(WHITE, (0, 0, S, S), ImageChops.multiply(shine.filter(ImageFilter.GaussianBlur(3)), fade))
    return icon.convert("RGB")


name, top, bottom, fill, shift = OPTIONS[sys.argv[2] if len(sys.argv) > 2 else "pointer"]
icon = full_icon(name, top, bottom, fill, shift)
icon.save("assets/icon.png", optimize=True)
icon.resize((48, 48), Image.LANCZOS).save("assets/favicon.png")

# Android draws the icon from layers and may crop to the middle two thirds, so the mascot is smaller.
front = centred(mascot(name, 640 if name == "close" else 580), down=20)
front.save("assets/android-icon-foreground.png", optimize=True)
outline = Image.new("RGBA", (S, S), CLEAR)
outline.paste(WHITE, (0, 0, S, S), front.getchannel("A"))
outline.save("assets/android-icon-monochrome.png", optimize=True)
background(top, bottom).convert("RGB").save("assets/android-icon-background.png", optimize=True)

os.makedirs("assets/mascot", exist_ok=True)
for pose in POSES:
    film = [Image.open(os.path.join(SRC, "move", f"{pose}-{k:02d}.png")).convert("RGBA") for k in range(ACROSS * DOWN)]
    # One crop for the whole film, a square around everything that is ever drawn, so nothing jumps.
    boxes = [f.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox() for f in film]
    left, top, right, low = (f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max)))
    side, middle, base = max(right - left, low - top) + 4, (left + right) / 2, low + 2
    square = tuple(round(v) for v in (middle - side / 2, base - side, middle + side / 2, base))
    film_sheet = Image.new("RGBA", (ACROSS * SIDE, DOWN * SIDE), CLEAR)
    for k, f in enumerate(film):
        film_sheet.paste(f.crop(square).resize((SIDE, SIDE), Image.LANCZOS), (k % ACROSS * SIDE, k // ACROSS * SIDE))
    film_sheet.quantize(256).save(f"assets/mascot/{pose}.png", optimize=True)
# The still picture while the app loads. Android shows it in a circle, so it has room around it.
centred(mascot("wave" if os.path.exists(os.path.join(SRC, "still", "wave.png")) else name, 400), size=640).save("assets/splash-icon.png", optimize=True)
# He also introduces the first class on the home screen.
centred(mascot("point", 270), size=300).quantize(192).save("assets/lessons/basics.png", optimize=True)
print("icon and mascot files written")
