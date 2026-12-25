"""Crops and sizes the Blender renders, and makes the app icon files.

    python3 scripts/trim_pictures.py RENDER_DIR      (run from app/, needs Pillow)

RENDER_DIR holds basics.png, hanoi.png, river.png and digits.png from make_pictures.py.
Writes assets/lessons/*.png (320 px) and the icon files in assets/.
"""
import sys

from PIL import Image

SRC = sys.argv[1].rstrip("/") + "/"
TEAL = (14, 90, 94)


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

# The app icon is the tutor on the app's teal. Android also wants it as separate layers.
robot = trimmed("basics", 1024, pad=0.0)
icon = Image.new("RGBA", (1024, 1024), TEAL + (255,))
large = robot.resize((720, 720), Image.LANCZOS)
icon.paste(large, (152, 152), large)
icon.convert("RGB").save("assets/icon.png", optimize=True)
icon.convert("RGB").resize((48, 48), Image.LANCZOS).save("assets/favicon.png")

small = robot.resize((560, 560), Image.LANCZOS)
foreground = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
foreground.paste(small, (232, 232), small)
foreground.save("assets/android-icon-foreground.png", optimize=True)
outline = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
outline.paste(Image.new("RGBA", small.size, (255, 255, 255, 255)), (232, 232), small.split()[3])
outline.save("assets/android-icon-monochrome.png", optimize=True)
Image.new("RGB", (1024, 1024), TEAL).save("assets/android-icon-background.png", optimize=True)
print("pictures and icons written")
