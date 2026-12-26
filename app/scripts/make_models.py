"""The models on the stage of the lessons (see Stage.js), made headless with Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/make_models.py -- OUT_DIR [name ...]
    ... -- OUT_DIR --moving [name ...]

The first writes one transparent picture of each model into OUT_DIR. The second writes, for the
models in FILMS, the 24 pictures of a loop into OUT_DIR. trim_models.py turns them into the files
of the app. Shapes, light and colours are those of make_pictures.py.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import make_pictures as P  # noqa: E402
from make_pictures import (BLUE, GREY, ORANGE, PINK, PURPLE, TEAL, WHITE, YELLOW, ball, box, cylinder, finish, lathe, made_by, magnifier,  # noqa: E402
                           material, move, slab, star, swing, there, tube, turned, words)

DARK, SKIN, NAVY, GREEN, RED = "#12282c", "#e8b48a", "#24356b", "#1f9d63", "#e2513b"


def cone(mat, low, high, tall, at, sides=48, rotation=(0, 0, 0), bevel=0.02, smooth=True):
    bpy.ops.mesh.primitive_cone_add(vertices=sides, radius1=low, radius2=high, depth=tall, location=at, rotation=rotation)
    return finish(bpy.context.object, mat, bevel, smooth)


def arc(at, radius, start, end, steps=20):
    """Points on part of a circle that faces the viewer. Angles in degrees, 0 is to the right."""
    return [(at[0] + radius * math.cos(math.radians(start + (end - start) * k / steps)), at[1], at[2] + radius * math.sin(math.radians(start + (end - start) * k / steps))) for k in range(steps + 1)]


# ---- people and animals

def eyes(z, y, apart=0.2, size=0.075):
    dark, light = material("eye", DARK, 0.2), material("glint", "#ffffff", 0.2)
    for side in (-1, 1):
        ball(dark, size, (side * apart, y, z), squash=(1, 0.6, 1.2))
        ball(light, size * 0.35, (side * apart + 0.02, y - size * 0.55, z + size * 0.4))


def person(shirt, hair, tall=1.0, skin=SKIN, long_hair=False):
    body, top, face = material("shirt", shirt, 0.5), material("hair", hair, 0.7), material("skin", skin, 0.5)
    cone(body, 0.62, 0.3, 1.05 * tall, (0, 0, 0.52 * tall), bevel=0.12)
    for side in (-1, 1):
        tube(body, [(side * 0.32, 0, 0.92 * tall), (side * 0.62, -0.12, 0.62 * tall), (side * 0.6, -0.36, 0.42 * tall)], 0.12)
        ball(face, 0.14, (side * 0.6, -0.42, 0.4 * tall))
    z = 1.05 * tall + 0.45
    ball(face, 0.52, (0, 0, z))
    ball(top, 0.55, (0, 0.1, z + 0.09), squash=(1, 0.95, 0.98))
    ball(top, 0.3, (-0.18, -0.24, z + 0.4), squash=(1.2, 0.7, 0.55))
    if long_hair:
        for side in (-1, 1):
            ball(top, 0.22, (side * 0.47, 0.05, z - 0.3), squash=(0.8, 1, 1.7))
    eyes(z - 0.02, -0.49)
    tube(material("mouth", "#a8483a", 0.4), arc((0, -0.51, z - 0.14), 0.14, 210, 330, 8), 0.022)


def child():
    person(YELLOW, "#4a2c1a", 0.82)


def writer():
    person(BLUE, "#2b2b35", 1.05, "#c98d62", True)


def animal(shade, light, ears):
    fur, pale, dark = material("fur", shade, 0.6), material("pale", light, 0.6), material("dark", DARK, 0.3)
    ball(fur, 0.6, (0, 0.25, 0.62), squash=(1, 1, 1.05))
    ball(pale, 0.36, (0, -0.2, 0.55), squash=(0.95, 0.7, 1.1))
    for side in (-1, 1):
        ball(fur, 0.18, (side * 0.3, -0.35, 0.14), squash=(1, 1.4, 0.75))
    ball(fur, 0.62, (0, -0.1, 1.5), squash=(1.08, 0.95, 0.95))
    eyes(1.58, -0.64, 0.24, 0.085)
    ears(fur, pale, dark)


def cat(shade=ORANGE, light="#ffe2bd"):
    def ears(fur, pale, dark):
        for side in (-1, 1):
            cone(fur, 0.24, 0.03, 0.45, (side * 0.4, -0.05, 2.08), rotation=(0, side * 0.3, 0))
            cone(material("ear", PINK, 0.6), 0.13, 0.02, 0.28, (side * 0.39, -0.2, 2.04), rotation=(0.1, side * 0.3, 0))
            for up in (-0.06, 0.06):
                tube(dark, [(side * 0.22, -0.66, 1.34 + up * 0.3), (side * 0.78, -0.6, 1.36 + up * 1.6)], 0.014)
        ball(pale, 0.17, (-0.1, -0.62, 1.32), squash=(1, 0.7, 0.8))
        ball(pale, 0.17, (0.1, -0.62, 1.32), squash=(1, 0.7, 0.8))
        ball(material("nose", PINK, 0.4), 0.06, (0, -0.76, 1.41))
        tube(fur, [(0.5, 0.45, 0.3), (0.95, 0.4, 0.35), (1.1, 0.35, 0.75), (0.95, 0.35, 1.1)], 0.11)
    animal(shade, light, ears)


def cat_grey():
    cat("#8d9bb5", "#e4e9f2")


def cat_black():
    cat("#4b4f63", "#c9cddd")


def dog(shade="#b5733c", light="#f4d9b8"):
    def ears(fur, pale, dark):
        floppy = material("ear", "#7a4a22", 0.6)
        for side in (-1, 1):
            ball(floppy, 0.26, (side * 0.62, -0.1, 1.5), squash=(0.55, 0.8, 1.55)).rotation_euler = (0, -side * 0.18, 0)
        ball(pale, 0.3, (0, -0.62, 1.32), squash=(1.05, 0.95, 0.75))
        ball(dark, 0.1, (0, -0.92, 1.44), squash=(1.2, 0.8, 0.85))
        ball(material("tongue", PINK, 0.4), 0.11, (0, -0.84, 1.1), squash=(0.8, 0.5, 1.2))
        tube(fur, [(0.45, 0.5, 0.5), (0.85, 0.5, 0.75), (1.0, 0.5, 1.1)], 0.1)
    animal(shade, light, ears)


def dog_white():
    dog("#efe3d2", "#ffffff")


# ---- things

def laptop():
    grey, dark = material("case", "#8fa3b8", 0.3), material("screen", NAVY, 0.3)
    box(grey, (2.3, 1.5, 0.12), (0, 0, 0.06), bevel=0.05)
    box(dark, (1.9, 0.75, 0.03), (0, 0.15, 0.13), bevel=0.01)
    def lid():
        box(grey, (2.3, 0.1, 1.5), (0, 0.72, 0.85), bevel=0.05)
        box(dark, (2.08, 0.04, 1.28), (0, 0.66, 0.86), bevel=0.02)
        for k, (wide, shade) in enumerate(((1.1, TEAL), (1.5, YELLOW), (0.8, PINK), (1.3, TEAL))):
            box(material("code", shade, 0.4), (wide, 0.03, 0.11), (-0.85 + wide / 2, 0.63, 1.3 - 0.27 * k), bevel=0.01)
    move(made_by(lid), turned((0, 0.72, 0.1), -12, "X"))


def rules():
    """A sheet with a list of rules."""
    paper = material("paper", "#fff8e6", 0.7)
    box(paper, (1.7, 0.08, 2.2), (0, 0, 1.15), bevel=0.05)
    for z in (0.05, 2.25):
        cylinder(material("roll", "#e9c79a", 0.6), 0.14, 1.95, (0, 0, z), rotation=(0, math.pi / 2, 0), bevel=0.04)
    for k in range(4):
        box(material("mark", (BLUE, ORANGE, PURPLE, TEAL)[k], 0.4), (0.2, 0.05, 0.2), (-0.55, -0.05, 1.83 - 0.44 * k), bevel=0.03)
        box(material("row", GREY, 0.6), (0.85, 0.05, 0.09), (0.12, -0.05, 1.83 - 0.44 * k), bevel=0.02)


def photo(build):
    """A picture in a white frame."""
    def make():
        box(material("frame", WHITE, 0.4), (2.5, 0.1, 2.7), (0, 0.9, 1.15), bevel=0.06)
        box(material("sky", "#bfe6f2", 0.6), (2.15, 0.06, 2.15), (0, 0.85, 1.28), bevel=0.02)
        parts = made_by(build)
        from mathutils import Matrix
        move(parts, Matrix.Translation((0, 0.45, 0.24)) @ Matrix.Scale(0.86, 4) @ Matrix.Scale(0.35, 4, (0, 1, 0)))
    return make


def knob():
    """A dial seen from the front. The app turns it."""
    cylinder(material("ring", NAVY, 0.35), 1.0, 0.2, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.06)
    cylinder(material("cap", YELLOW, 0.3), 0.74, 0.4, (0, -0.1, 1), rotation=(math.pi / 2, 0, 0), bevel=0.12)
    box(material("mark", DARK, 0.4), (0.13, 0.06, 0.5), (0, -0.32, 1.38), bevel=0.03)


def machine():
    """The learning machine: numbers go in on the left, an answer comes out on the right."""
    case, dark = material("case", TEAL, 0.35), material("dark", NAVY, 0.35)
    box(case, (3.0, 1.3, 1.9), (0, 0, 1.15), bevel=0.22)
    box(dark, (2.5, 0.08, 1.4), (0, -0.64, 1.15), bevel=0.1)
    for side in (-1, 1):
        cone(material("mouth", ORANGE if side < 0 else GREEN, 0.4), 0.5, 0.3, 0.5, (side * 1.7, 0, 1.15), rotation=(0, side * -math.pi / 2, 0), bevel=0.05)
        box(dark, (0.4, 0.9, 0.22), (side * 1.0, 0, 0.12), bevel=0.06)
    for i in range(3):
        for j in range(2):
            x, z = -0.75 + 0.75 * i, 1.48 - 0.66 * j
            def dial():
                cylinder(material("cap", (YELLOW, PINK, ORANGE, "#7fd6ff", YELLOW, PINK)[i + 3 * j], 0.3), 0.25, 0.2, (x, -0.74, z), rotation=(math.pi / 2, 0, 0), bevel=0.06)
                box(dark, (0.06, 0.05, 0.2), (x, -0.86, z + 0.11), bevel=0.01)
            move(made_by(dial), turned((x, 0, z), 40 * (i - j) + 70 * swing(1, 0.17 * (i + 3 * j)), "Y"))


def speaker():
    box(material("case", PURPLE, 0.4), (1.3, 0.9, 2.0), (0, 0, 1.0), bevel=0.14)
    for z, r in ((0.7, 0.45), (1.52, 0.26)):
        cylinder(material("cone", DARK, 0.4), r, 0.1, (0, -0.46, z), rotation=(math.pi / 2, 0, 0))
        ball(material("dome", GREY, 0.3), r * 0.45, (0, -0.5, z), squash=(1, 0.5, 1))


def target():
    for k, (r, shade) in enumerate(((1.1, RED), (0.82, "#ffffff"), (0.54, RED), (0.26, YELLOW))):
        cylinder(material("ring", shade, 0.45), r, 0.12, (0, -0.05 * k, 1.1), rotation=(math.pi / 2, 0, 0), bevel=0.03)


def dart():
    """It points to the left and down, at the target."""
    def one():
        cone(material("tip", GREY, 0.2), 0.07, 0.005, 0.4, (0, 0, 0.2), rotation=(math.pi, 0, 0), bevel=0)
        cylinder(material("shaft", BLUE, 0.3), 0.1, 0.8, (0, 0, 0.8))
        for a in (0, 90):
            move(made_by(lambda: slab(material("wing", ORANGE, 0.4), (0, 0, 1.35), [(-0.05, -0.25), (-0.32, 0.05), (-0.32, 0.4), (0.32, 0.4), (0.32, 0.05), (0.05, -0.25)], 0.05, 0.01)), turned((0, 0, 0), a, "Z"))
    move(made_by(one), turned((0, 0, 0), 50, "Y"))


def exam():
    box(material("paper", "#ffffff", 0.7), (1.7, 0.08, 2.2), (0, 0, 1.1), bevel=0.04)
    for k in range(3):
        words(material("ink", BLUE, 0.5), "?", (-0.52, -0.06, 1.75 - 0.6 * k), 0.5)
        box(material("row", GREY, 0.6), (0.85, 0.05, 0.1), (0.18, -0.05, 1.83 - 0.6 * k), bevel=0.02)
        box(material("row", "#c9d6d8", 0.6), (0.6, 0.05, 0.1), (0.06, -0.05, 1.63 - 0.6 * k), bevel=0.02)


def gamepad():
    case = material("case", PURPLE, 0.35)
    box(case, (2.0, 0.45, 0.95), (0, 0, 1.05), bevel=0.22)
    for side in (-1, 1):
        ball(case, 0.52, (side * 0.92, 0, 0.86), squash=(0.9, 0.5, 1.25)).rotation_euler = (0, -side * 0.3, 0)
    for size in ((0.5, 0.1, 0.16), (0.16, 0.11, 0.5)):
        box(material("cross", WHITE, 0.4), size, (-0.75, -0.27, 1.12), bevel=0.03)
    for dx, dz, shade in ((0, 0.19, YELLOW), (0.19, 0, PINK), (-0.19, 0, TEAL), (0, -0.19, ORANGE)):
        ball(material("button", shade, 0.3), 0.11, (0.75 + dx, -0.26, 1.12 + dz), squash=(1, 0.6, 1))


def safe():
    """A box with a lock: what is kept back for the test."""
    box(material("case", NAVY, 0.35), (2.1, 1.4, 1.5), (0, 0, 0.75), bevel=0.1)
    box(material("band", YELLOW, 0.3), (2.16, 1.46, 0.2), (0, 0, 1.05), bevel=0.04)
    box(material("lock", YELLOW, 0.25), (0.56, 0.2, 0.5), (0, -0.78, 0.85), bevel=0.07)
    tube(material("bow", GREY, 0.2), arc((0, -0.78, 1.1), 0.17, 0, 180), 0.05)
    ball(material("hole", DARK, 0.4), 0.075, (0, -0.89, 0.88), squash=(1, 0.4, 1))


def check():
    tube(material("green", GREEN, 0.35), [(-0.7, 0, 0.85), (-0.15, 0, 0.3), (0.85, 0, 1.55)], 0.2)


def cross():
    for a, thick in ((45, 0.34), (-45, 0.33)):      # not the same thickness, or the two would flicker where they meet
        move(made_by(lambda: box(material("red", RED, 0.35), (0.36, thick, 1.9), (0, 0, 1), bevel=0.12)), turned((0, 0, 1), a, "Y"))


def question():
    words(material("mark", PURPLE, 0.35), "?", (0, 0, 1), 2.4).data.extrude = 0.16


def bulb():
    ball(material("glass", "#ffd95c", 0.15), 0.72, (0, 0, 1.45))
    cone(material("glass", "#ffd95c", 0.15), 0.34, 0.6, 0.5, (0, 0, 0.85), bevel=0.05)
    for z in (0.5, 0.34, 0.18):
        cylinder(material("screw", "#8fa3b8", 0.25), 0.32, 0.13, (0, 0, z), bevel=0.05)
    for a in (20, 55, 90, 125, 160):
        far = 1.12
        x, z = math.cos(math.radians(a)), math.sin(math.radians(a))
        tube(material("ray", ORANGE, 0.4), [(far * x, 0, 1.45 + far * z), ((far + 0.3) * x, 0, 1.45 + (far + 0.3) * z)], 0.06)


def gold_star():
    star(material("star", "#ffc93c", 0.25), (0, 0, 1), 1.0, 0.36)


def flag():
    tube(material("pole", DARK, 0.4), [(-0.5, 0, 0), (-0.5, 0, 2.3)], 0.06)
    slab(material("cloth", ORANGE, 0.4), (0.12, 0, 1.75), [(-0.58, 0.45), (0.75, 0.05), (-0.58, -0.4)], 0.1)
    cylinder(material("base", NAVY, 0.4), 0.42, 0.14, (-0.5, 0, 0.07))


def round_again():
    """An arrow that goes round in a circle."""
    mat = material("arrow", ORANGE, 0.35)
    for start in (20, 200):
        tube(mat, arc((0, 0, 1), 0.8, start, start + 125), 0.12)
        end = math.radians(start + 138)
        cone(mat, 0.3, 0.01, 0.46, (0.8 * math.cos(end), 0, 1 + 0.8 * math.sin(end)), rotation=(0, -end, 0), bevel=0.01)


def glass():
    magnifier((0, 0, 1), 1.0)


def cards():
    """Quiz cards, fanned out."""
    P.T = 0.5
    P.mix()
    P.T = None


def stairs():
    """Lessons one after another, with a flag on top."""
    for k, shade in enumerate((TEAL, BLUE, PURPLE, ORANGE)):
        box(material("step", shade, 0.4), (0.62, 0.9, 0.45 * (k + 1)), (-0.96 + 0.64 * k, 0, 0.225 * (k + 1)), bevel=0.05)
    tube(material("pole", DARK, 0.4), [(0.96, 0, 1.8), (0.96, 0, 2.7)], 0.045)
    slab(material("cloth", YELLOW, 0.4), (1.2, 0, 2.48), [(-0.22, 0.2), (0.32, 0.0), (-0.22, -0.2)], 0.07, 0.02)


def shades():
    """A blindfold: something not seen before."""
    box(material("curtain rail", DARK, 0.4), (2.7, 0.12, 0.12), (0, 0, 2.4), bevel=0.05)
    for side in (-1, 1):
        for k in range(4):
            cylinder(material("curtain", PINK if k % 2 else "#c73f78", 0.6), 0.19, 2.25, (side * (0.17 + 0.32 * k), 0, 1.22), bevel=0.06)


MODELS = {f.__name__: f for f in (child, writer, cat, cat_grey, cat_black, dog, dog_white, laptop, rules, knob, machine, speaker, target, dart, exam, gamepad, safe, check, cross, question,
                                  bulb, gold_star, flag, round_again, glass, cards, stairs, shades)}
MODELS.update(photo_cat=photo(cat), photo_dog=photo(dog), photo_cat_grey=photo(cat_grey), photo_dog_white=photo(dog_white))
# Models with a loop of their own.
FILMS = {"machine": machine}
FLAT = ("knob", "target", "check", "cross", "question", "gold_star", "round_again", "glass", "exam", "rules", "shades")   # seen straight from the front

if __name__ == "__main__":
    source = FILMS if P.MOVING else MODELS
    for name in P.WANTED or source:
        side = 0.0 if name == "knob" else -0.7 if name in FLAT else -1.9
        for k in range(P.FRAMES if P.MOVING else 1):
            P.T = k / P.FRAMES if P.MOVING else None
            scene = P.new_scene(size=480)
            source[name]()
            P.light_and_camera(scene, target=(0, 0, 1.15), distance=10.5, height=1.15 if name == "knob" else 2.4, side=side, lens=70)
            P.render(scene, name)
        print("DONE", name, flush=True)
