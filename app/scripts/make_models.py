"""The models on the stage of the lessons (see Stage.js), made headless with Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/make_models.py -- OUT_DIR [name ...]
    ... -- OUT_DIR --shapes [name ...]

The first writes one transparent picture of each model into OUT_DIR. trim_models.py turns them into the
files of the app. The second writes the 3D shape of each model as a .glb file, which other programs can
open. Those are kept in models3d/. The films, in which an idea is at work, come from make_films.py.
Shapes, light and colours are those of make_pictures.py.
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


def girl():
    person(PINK, "#7a3b1d", 0.84, long_hair=True)
    for side in (-1, 1):                       # a bow in the hair
        ball(material("bow", YELLOW, 0.4), 0.13, (0.3 + 0.12 * side, -0.36, 1.78 - 0.05 * side), (1, 0.55, 0.8))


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


# ---- for the lessons after the basics

DISC = P.DISCS


def pegs(*discs):
    """One peg of the tower, with discs by size: 0 is the largest."""
    def build():
        wood = material("wood", "#e9c79a", 0.7)
        box(wood, (2.1, 1.5, 0.22), (0, 0, 0.11), bevel=0.07)
        cylinder(wood, 0.09, 2.0, (0, 0, 1.2), bevel=0.04)
        for i, size in enumerate(discs):
            cylinder(material("disc", DISC[4 - size], 0.4), 0.92 - 0.14 * size, 0.3, (0, 0, 0.39 + 0.32 * i), bevel=0.1)
    return build


def disc():
    cylinder(material("disc", DISC[4], 0.4), 0.8, 0.42, (0, 0, 1), bevel=0.12)


def house():
    P.house((0, 0, 0), 1.7, WHITE, ORANGE)


def coin():
    gold = material("gold", "#ffc93c", 0.2)
    cylinder(gold, 1.0, 0.24, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.07)
    cylinder(material("inside", "#f0ad1e", 0.3), 0.76, 0.27, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.02)
    words(material("mark", "#fff6dc", 0.4), "1", (0, -0.17, 1), 1.0)


def notebook():
    box(material("cover", PINK, 0.4), (1.9, 0.22, 2.3), (0, 0.05, 1.15), bevel=0.08)
    box(material("page", "#fffaf0", 0.7), (1.6, 0.1, 2.0), (0.08, -0.08, 1.15), bevel=0.02)
    for k in range(5):
        box(material("row", GREY, 0.6), (1.1 - 0.22 * (k % 2), 0.03, 0.08), (0.1 - 0.11 * (k % 2), -0.15, 1.85 - 0.34 * k), bevel=0.01)
        tube(material("ring", NAVY, 0.3), arc((-0.92, -0.05, 2.0 - 0.42 * k), 0.13, 0, 360), 0.035)


def boat():
    slab(material("hull", "#b5733c", 0.6), (0, 0, 0.5), [(-1.3, 0.4), (1.3, 0.4), (0.9, -0.3), (-0.9, -0.3)], 1.0, 0.1)
    tube(material("mast", DARK, 0.5), [(0, 0, 0.8), (0, 0, 2.5)], 0.05)
    slab(material("sail", WHITE, 0.5), (0.1, 0, 1.0), [(0, 1.4), (1.0, 0.1), (0, 0.1)], 0.06, 0.02)


def wolf():
    def ears(fur, pale, dark):
        for side in (-1, 1):
            cone(fur, 0.2, 0.02, 0.55, (side * 0.38, 0, 2.12), rotation=(0, side * 0.2, 0))
        ball(pale, 0.32, (0, -0.66, 1.32), squash=(0.85, 1.25, 0.7))
        ball(dark, 0.1, (0, -1.05, 1.42))
        tube(fur, [(0.5, 0.5, 0.3), (0.95, 0.5, 0.45), (1.2, 0.5, 0.85)], 0.15)
    animal("#7d86a8", "#dfe3ee", ears)


def goat():
    def ears(fur, pale, dark):
        horn = material("horn", "#b08d57", 0.5)
        for side in (-1, 1):
            tube(horn, [(side * 0.2, 0, 2.0), (side * 0.3, 0.05, 2.3), (side * 0.52, 0.15, 2.45)], 0.075)
            ball(fur, 0.2, (side * 0.72, 0, 1.6), squash=(1.5, 0.6, 0.6))
        ball(material("nose", PINK, 0.5), 0.17, (0, -0.7, 1.3), squash=(1.2, 0.7, 0.75))
        cone(fur, 0.14, 0.02, 0.4, (0, -0.55, 0.95), rotation=(math.pi, 0, 0))
    animal("#f4ead8", "#ffffff", ears)


def horse():
    def ears(fur, pale, dark):
        mane = material("mane", "#4a2c1a", 0.7)
        for side in (-1, 1):
            cone(fur, 0.14, 0.03, 0.4, (side * 0.32, 0, 2.12))
        for k in range(4):
            ball(mane, 0.2, (0, 0.05 + 0.13 * k, 2.12 - 0.12 * k * k * 0.6))
        ball(pale, 0.36, (0, -0.68, 1.22), squash=(0.95, 0.9, 0.85))
        for side in (-1, 1):
            ball(dark, 0.05, (side * 0.13, -0.99, 1.28))
    animal("#a5683a", "#e9cba6", ears)


def cabbage():
    ball(material("leaf", "#58b368", 0.7), 0.9, (0, 0, 0.8), squash=(1, 1, 0.88))
    for a in range(5):
        ball(material("light", "#8fd08a", 0.7), 0.5, (0.5 * math.cos(a * 1.26), 0.5 * math.sin(a * 1.26) - 0.25, 1.05), squash=(1, 1, 0.8))


def hay():
    straw = material("straw", "#e8c252", 0.8)
    box(straw, (2.2, 1.3, 1.2), (0, 0, 0.6), bevel=0.12)
    for x in (-0.55, 0.55):
        box(material("band", "#b5733c", 0.6), (0.1, 1.36, 1.26), (x, 0, 0.6), bevel=0.02)
    for k in range(9):
        tube(straw, [(-0.9 + 0.22 * k, -0.6, 1.1), (-1.0 + 0.25 * k, -0.7, 1.45 - 0.08 * (k % 3))], 0.03)


def scales():
    """A balance with two empty pans."""
    metal = material("metal", "#ffc93c", 0.2)
    cylinder(material("foot", NAVY, 0.35), 0.6, 0.2, (0, 0, 0.1), bevel=0.06)
    tube(metal, [(0, 0, 0.2), (0, 0, 2.2)], 0.08)
    tube(metal, [(-1.25, 0, 2.1), (1.25, 0, 2.1)], 0.065)
    ball(metal, 0.14, (0, 0, 2.28))
    for side in (-1, 1):
        for dx in (-0.45, 0.45):
            tube(material("string", GREY, 0.4), [(side * 1.25, 0, 2.1), (side * 1.25 + dx, 0, 1.15)], 0.02)
        cone(metal, 0.3, 0.58, 0.2, (side * 1.25, 0, 1.06), bevel=0.04)


def shelf():
    """Pictures kept on a shelf: a memory."""
    wood = material("wood", "#c98d55", 0.6)
    for z in (0.08, 0.92, 1.76, 2.6):
        box(wood, (2.7, 0.8, 0.12), (0, 0, z), bevel=0.03)
    for x in (-1.32, 1.32):
        box(wood, (0.12, 0.8, 2.6), (x, 0, 1.33), bevel=0.03)
    for i in range(4):
        for j in range(3):
            box(material("card", WHITE, 0.5), (0.5, 0.06, 0.62), (-0.96 + 0.64 * i, -0.3, 0.46 + 0.84 * j), bevel=0.03)
            box(material("face", (TEAL, ORANGE, PURPLE, YELLOW, PINK)[(i + 2 * j) % 5], 0.4), (0.36, 0.04, 0.44), (-0.96 + 0.64 * i, -0.34, 0.48 + 0.84 * j), bevel=0.02)


def one_book(shade, at=(0, 0, 0)):
    x, y, z = at
    box(material("cover", shade, 0.4), (1.7, 0.5, 2.2), (x, y, z + 1.1), bevel=0.07)
    box(material("page", "#fffaf0", 0.7), (1.6, 0.36, 2.06), (x + 0.09, y, z + 1.1), bevel=0.02)
    box(material("sign", YELLOW, 0.4), (0.95, 0.04, 0.5), (x, y - 0.26, z + 1.55), bevel=0.03)


def book():
    one_book(BLUE)


def library():
    wood = material("wood", "#8a5a34", 0.6)
    for z in (0.08, 1.3, 2.52):
        box(wood, (2.9, 0.8, 0.13), (0, 0, z), bevel=0.03)
    for x in (-1.42, 1.42):
        box(wood, (0.13, 0.8, 2.55), (x, 0, 1.3), bevel=0.03)
    for j in range(2):
        x = -1.22
        for k in range(8):
            wide = 0.24 + 0.08 * ((k * 5 + j) % 3)
            tall = 0.82 + 0.1 * ((k * 3 + j) % 3)
            box(material("spine", (BLUE, ORANGE, PURPLE, TEAL, PINK, YELLOW)[(k * 5 + j * 2) % 6], 0.45), (wide, 0.55, tall), (x + wide / 2, -0.08, 0.15 + 1.22 * j + tall / 2), bevel=0.03)
            x += wide + 0.02
            if x > 1.1:
                break


def key():
    gold = material("gold", "#ffc93c", 0.2)
    tube(gold, arc((-0.75, 0, 1), 0.42, 0, 360, 40), 0.13)
    tube(gold, [(-0.33, 0, 1), (1.2, 0, 1)], 0.11)
    for x, tall in ((0.75, 0.4), (1.08, 0.5)):
        box(gold, (0.18, 0.18, tall), (x, 0, 1 - tall / 2), bevel=0.04)


def padlock():
    tube(material("bow", GREY, 0.2), [(-0.5, 0, 1.1)] + arc((0, 0, 1.6), 0.5, 180, 0) + [(0.5, 0, 1.1)], 0.13)
    box(material("case", YELLOW, 0.3), (1.6, 0.6, 1.25), (0, 0, 0.62), bevel=0.14)
    ball(material("hole", DARK, 0.4), 0.17, (0, -0.31, 0.75), squash=(1, 0.3, 1))
    box(material("hole", DARK, 0.4), (0.13, 0.06, 0.35), (0, -0.31, 0.52), bevel=0.02)


def eye():
    ball(material("white", "#ffffff", 0.2), 1.0, (0, 0, 1), squash=(1.35, 0.5, 0.85))
    ball(material("iris", BLUE, 0.2), 0.5, (0, -0.36, 1), squash=(1, 0.5, 1))
    ball(material("pupil", DARK, 0.15), 0.26, (0, -0.57, 1), squash=(1, 0.4, 1))
    ball(material("glint", "#ffffff", 0.1), 0.09, (0.13, -0.68, 1.14))


def pie():
    """A pie cut into one large and two small pieces."""
    for start, end, shade, out in ((95, 305, ORANGE, 0.0), (308, 377, TEAL, 0.1), (20, 92, PURPLE, 0.1)):
        a = math.radians((start + end) / 2)
        shape = [(0, 0)] + [(1.1 * math.cos(math.radians(start + (end - start) * k / 24)), 1.1 * math.sin(math.radians(start + (end - start) * k / 24))) for k in range(25)]
        slab(material("piece", shade, 0.4), (out * math.cos(a), 0, 1.1 + out * math.sin(a)), shape, 0.4, 0.05)


def apple():
    red = material("skin", RED, 0.25)
    for side in (-1, 1):
        ball(red, 0.72, (side * 0.22, 0, 0.8), squash=(1, 1, 1.05))
    tube(material("stem", "#6b4423", 0.6), [(0, 0, 1.4), (0.08, 0, 1.85)], 0.06)
    ball(material("leaf", GREEN, 0.5), 0.28, (0.36, 0, 1.75), squash=(1.2, 0.4, 0.5))


def strawberry():
    red = material("skin", "#e2384a", 0.3)
    ball(red, 0.85, (0, 0, 1.2), squash=(1, 1, 0.95))
    cone(red, 0.1, 0.8, 0.95, (0, 0, 0.6), bevel=0.05)
    for a in range(6):
        ball(material("leaf", GREEN, 0.5), 0.3, (0.38 * math.cos(a * 1.05), 0.38 * math.sin(a * 1.05), 1.98), squash=(1, 1, 0.4))
    for x, z in ((-0.4, 1.35), (0, 1.5), (0.4, 1.35), (-0.22, 1.0), (0.22, 1.0), (0, 0.65)):
        ball(material("seed", "#ffe27a", 0.4), 0.05, (x, -math.sqrt(max(0.05, 0.72 - x * x - (z - 1.25) ** 2)) - 0.02, z))


def forger():
    """A painter with a beret and an eye mask."""
    person(PURPLE, "#7a3b1d", 1.0, "#e8b48a")
    ball(material("beret", RED, 0.5), 0.5, (-0.1, 0, 2.02), squash=(1.2, 1, 0.42))
    box(material("mask", DARK, 0.4), (0.92, 0.12, 0.26), (0, -0.47, 1.52), bevel=0.06)
    for side in (-1, 1):
        ball(material("white", "#ffffff", 0.3), 0.09, (side * 0.2, -0.54, 1.52), squash=(1, 0.4, 1))
        ball(material("dot", DARK, 0.3), 0.045, (side * 0.2, -0.58, 1.52), squash=(1, 0.4, 1))
    tube(material("brush", "#b5733c", 0.5), [(0.62, -0.5, 0.3), (0.95, -0.6, 1.0)], 0.05)
    ball(material("paint", TEAL, 0.3), 0.12, (0.98, -0.61, 1.08), squash=(0.8, 0.8, 1.4))


def detective():
    person("#a57a4a", "#2b2b35", 1.0, "#c98d62")
    hat = material("hat", "#7a5a36", 0.6)
    cylinder(hat, 0.78, 0.09, (0, 0, 1.82), bevel=0.04)
    cone(hat, 0.5, 0.4, 0.42, (0, 0.03, 2.05), bevel=0.08)
    magnifier((0.75, -0.65, 0.95), 0.42)


def doctor():
    person(WHITE, "#4a2c1a", 1.05, "#c98d62", True)
    tube(material("tube", NAVY, 0.3), [(-0.24, -0.3, 1.0), (-0.2, -0.5, 0.65), (0, -0.56, 0.5), (0.2, -0.5, 0.65), (0.24, -0.3, 1.0)], 0.035)
    ball(material("disc", GREY, 0.2), 0.09, (0, -0.6, 0.47))


def nurse():
    person("#7fd6cf", "#2b2b35", 1.05)
    box(material("cap", "#ffffff", 0.4), (0.6, 0.3, 0.26), (0, -0.12, 2.1), bevel=0.06)
    for size in ((0.2, 0.05, 0.06), (0.06, 0.05, 0.2)):
        box(material("cross", RED, 0.4), size, (0, -0.29, 2.12), bevel=0.01)


def shopper():
    person(GREEN, "#7a3b1d", 1.0)
    basket_at((0.62, -0.55, 0.05), 0.45)


def basket_at(at, size):
    x, y, z = at
    cone(material("basket", "#d9a05b", 0.7), 0.6 * size, 0.85 * size, 0.8 * size, (x, y, z + 0.4 * size), bevel=0.04)
    tube(material("handle", "#a8703a", 0.6), [(x + 0.75 * size * math.cos(a), y, z + 0.8 * size + 0.75 * size * math.sin(a)) for a in (k * math.pi / 14 for k in range(15))], 0.06 * size + 0.01)


def scissors():
    for side, shade in ((-1, ORANGE), (1, ORANGE)):
        tube(material("blade", "#aebcc6", 0.15), [(side * -0.1, 0, 0.95), (side * 0.5, 0, 2.2)], 0.085)
        tube(material("grip", shade, 0.35), arc((side * 0.45, 0, 0.42), 0.34, 0, 360, 30), 0.1)
        tube(material("grip", shade, 0.35), [(side * 0.28, 0, 0.7), (side * -0.1, 0, 0.98)], 0.085)
    ball(material("screw", NAVY, 0.3), 0.1, (0, -0.1, 1.1))


def globe():
    ball(material("sea", "#3d9be0", 0.25), 0.95, (0, 0, 1.35))
    land = material("land", "#58b368", 0.6)
    for x, z, a, b in ((-0.35, 1.7, 0.42, 0.3), (0.32, 1.35, 0.32, 0.45), (-0.3, 0.95, 0.24, 0.32), (0.4, 1.95, 0.22, 0.14)):
        y = -math.sqrt(max(0.02, 0.9 - x * x - (z - 1.35) ** 2))
        ball(land, 1.0, (x, y * 0.93, z), squash=(a, 0.12, b))
    tube(material("arm", NAVY, 0.3), arc((0, 0, 1.35), 1.12, -80, 80), 0.06)
    cylinder(material("foot", NAVY, 0.3), 0.55, 0.14, (0, 0, 0.07), bevel=0.05)


def city():
    for k, (x, wide, tall, shade) in enumerate(((-1.1, 0.6, 1.3, BLUE), (-0.45, 0.62, 2.1, TEAL), (0.25, 0.66, 1.6, ORANGE), (0.95, 0.6, 1.05, PURPLE))):
        box(material("wall", shade, 0.5), (wide, 0.7, tall), (x, 0, tall / 2), bevel=0.05)
        for i in range(2):
            for j in range(int(tall / 0.38)):
                box(material("window", "#fff3b0", 0.4), (0.13, 0.04, 0.17), (x - 0.13 + 0.26 * i, -0.36, 0.28 + 0.36 * j), bevel=0.01)


def calculator():
    box(material("case", "#3b4a63", 0.4), (1.5, 0.3, 2.1), (0, 0, 1.05), bevel=0.1)
    box(material("screen", "#bfe8c9", 0.4), (1.2, 0.06, 0.45), (0, -0.16, 1.72), bevel=0.03)
    for i in range(4):
        for j in range(3):
            box(material("key", ORANGE if j == 2 else WHITE, 0.5), (0.3, 0.1, 0.22), (-0.42 + 0.42 * j, -0.17, 1.25 - 0.31 * i), bevel=0.03)


def wrench():
    metal = material("metal", "#8fa3b8", 0.2)
    def one():
        tube(metal, [(0, 0, 0.3), (0, 0, 1.6)], 0.15)
        tube(metal, arc((0, 0, 1.95), 0.34, -230, 50), 0.14)
        tube(metal, arc((0, 0, 0.1), 0.24, 0, 360), 0.11)
    move(made_by(one), turned((0, 0, 1), 35, "Y"))


def stop():
    shape = [(1.05 * math.cos(math.pi / 8 + k * math.pi / 4), 1.05 * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    slab(material("rim", "#ffffff", 0.4), (0, 0, 1.6), [(a * 1.1, b * 1.1) for a, b in shape], 0.12)
    slab(material("red", RED, 0.4), (0, -0.05, 1.6), shape, 0.14)
    words(material("ink", "#ffffff", 0.5), "STOP", (0, -0.15, 1.6), 0.66)
    tube(material("pole", GREY, 0.3), [(0, 0.1, 0), (0, 0.1, 0.7)], 0.07)


def hourglass():
    wood, sand = material("wood", "#b5733c", 0.5), material("sand", "#ffd23f", 0.6)
    for z in (0.08, 2.32):
        cylinder(wood, 0.75, 0.16, (0, 0, z), bevel=0.05)
    pale = material("glass", "#d8f0f4", 0.1)
    cone(pale, 0.6, 0.1, 1.0, (0, 0, 0.7)); cone(pale, 0.1, 0.6, 1.0, (0, 0, 1.7))
    cone(sand, 0.62, 0.2, 0.5, (0, -0.03, 0.45)); cone(sand, 0.13, 0.4, 0.5, (0, -0.06, 1.55))
    for x in (-0.66, 0.66):
        tube(wood, [(x, 0, 0.1), (x, 0, 2.3)], 0.05)


def marble():
    ball(material("ball", RED, 0.15), 0.9, (0, 0, 1))


def funnel():
    cone(material("funnel", TEAL, 0.3), 0.28, 1.1, 1.1, (0, 0, 1.6), bevel=0.05)
    cylinder(material("funnel", TEAL, 0.3), 0.24, 0.7, (0, 0, 0.75))
    cylinder(material("inside", "#157a73", 0.5), 1.0, 0.05, (0, 0, 2.15))


def cog(cracked):
    def build():
        mat = material("metal", "#8fa3b8", 0.25)
        cylinder(mat, 0.85, 0.36, (0, 0, 1.1), rotation=(math.pi / 2, 0, 0), bevel=0.06)
        for k in range(8):
            if not (cracked and k == 1):
                move(made_by(lambda: box(mat, (0.36, 0.34, 0.4), (0, 0, 2.02), bevel=0.05)), turned((0, 0, 1.1), 45 * k, "Y"))
        cylinder(material("hole", NAVY, 0.4), 0.3, 0.4, (0, 0, 1.1), rotation=(math.pi / 2, 0, 0))
        if cracked:
            tube(material("crack", RED, 0.4), [(0.62, -0.2, 1.75), (0.42, -0.2, 1.5), (0.6, -0.2, 1.3), (0.36, -0.2, 1.05), (0.5, -0.2, 0.75)], 0.05)
    return build


def phone():
    box(material("case", NAVY, 0.3), (1.25, 0.2, 2.3), (0, 0, 1.15), bevel=0.09)
    box(material("screen", "#dff4f6", 0.3), (1.08, 0.04, 1.95), (0, -0.1, 1.17), bevel=0.03)
    for z, x, wide, shade in ((1.8, -0.12, 0.7, TEAL), (1.4, 0.12, 0.7, ORANGE), (1.0, -0.12, 0.7, TEAL), (0.6, 0.18, 0.55, ORANGE)):
        box(material("bubble", shade, 0.4), (wide, 0.04, 0.26), (x, -0.13, z), bevel=0.05)


def envelope():
    box(material("paper", "#fff8e6", 0.6), (2.3, 0.14, 1.5), (0, 0, 1), bevel=0.05)
    slab(material("flap", "#f0d9a8", 0.6), (0, -0.09, 1), [(-1.12, 0.72), (1.12, 0.72), (0, -0.15)], 0.06, 0.02)
    ball(material("seal", RED, 0.3), 0.17, (0, -0.14, 0.92), squash=(1, 0.4, 1))


def iris(shade, size):
    def build():
        tube(material("stem", GREEN, 0.5), [(0, 0, 0), (0.05, 0, 0.6), (0, 0, 1.3)], 0.06)
        ball(material("leaf", GREEN, 0.5), 0.45, (0.4, 0, 0.5), squash=(1, 0.3, 0.35)).rotation_euler = (0, -0.6, 0)
        petal, sepal = material("petal", shade, 0.4), material("sepal", "#c9b6ee", 0.4)
        for a in (90, 210, 330):
            x, z = math.cos(math.radians(a)), math.sin(math.radians(a))
            ball(petal, size, (0.52 * size / 0.5 * x, -0.05, 1.75 + 0.52 * size / 0.5 * z), squash=(1, 0.3, 0.62)).rotation_euler = (0, -math.radians(a), 0)
        for a in (30, 150, 270):
            x, z = math.cos(math.radians(a)), math.sin(math.radians(a))
            ball(sepal, 0.4, (0.5 * x, 0.05, 1.75 + 0.5 * z), squash=(1, 0.3, 0.45)).rotation_euler = (0, -math.radians(a), 0)
        ball(material("heart", YELLOW, 0.4), 0.19, (0, -0.2, 1.75))
    return build


def ruler():
    box(material("ruler", YELLOW, 0.45), (3.0, 0.12, 0.6), (0, 0, 1), bevel=0.04)
    for k in range(13):
        box(material("tick", DARK, 0.5), (0.03, 0.03, 0.3 if k % 3 == 0 else 0.17), (-1.35 + 0.225 * k, -0.07, 1.27 - (0.15 if k % 3 == 0 else 0.085)), bevel=0)


def shop():
    box(material("wall", "#fff4dc", 0.6), (2.4, 1.3, 1.6), (0, 0, 0.8), bevel=0.04)
    for k in range(6):
        box(material("awning", RED if k % 2 else "#ffffff", 0.5), (0.42, 0.75, 0.16), (-1.05 + 0.42 * k, -0.8, 1.55), bevel=0.04).rotation_euler = (0.45, 0, 0)
    box(material("window", "#bfe6f2", 0.2), (1.1, 0.05, 0.75), (-0.45, -0.66, 0.75), bevel=0.02)
    box(material("door", "#8a5a34", 0.5), (0.52, 0.05, 1.05), (0.72, -0.66, 0.53), bevel=0.02)
    box(material("sign", NAVY, 0.4), (1.6, 0.12, 0.4), (0, -0.55, 2.0), bevel=0.05)
    words(material("ink", "#ffffff", 0.5), "SHOP", (0, -0.64, 2.0), 0.36)


def face(shade, bend, angry=False):
    def build():
        dark = material("dark", DARK, 0.3)
        ball(material("face", shade, 0.3), 1.0, (0, 0, 1))
        for side in (-1, 1):
            ball(dark, 0.12, (side * 0.32, -0.92, 1.22), squash=(1, 0.5, 1.3))
            if angry:
                tube(dark, [(side * 0.52, -0.9, 1.56), (side * 0.18, -0.98, 1.4)], 0.045)
        if bend:
            tube(dark, [(0.42 * math.sin(a), -0.99, 0.78 - bend * 0.16 * math.cos(a) + bend * 0.05) for a in (i * math.pi / 14 - math.pi / 2.4 for i in range(12))], 0.05)
        else:
            tube(dark, [(-0.3, -0.97, 0.72), (0.3, -0.97, 0.72)], 0.05)
    return build


def bag():
    cloth = material("cloth", "#d9a05b", 0.75)
    ball(cloth, 1.0, (0, 0, 0.95), squash=(1.05, 0.85, 0.95))
    cone(cloth, 0.62, 0.42, 0.5, (0, 0, 1.75), bevel=0.05)
    cone(cloth, 0.36, 0.68, 0.4, (0, 0, 2.1), bevel=0.05)
    cylinder(material("rope", RED, 0.5), 0.43, 0.12, (0, 0, 1.92), bevel=0.05)


def pit():
    cylinder(material("ground", "#7fb069", 0.8), 1.3, 0.3, (0, 0, 0.15), bevel=0.1)
    cylinder(material("hole", DARK, 0.6), 0.88, 0.04, (0, 0, 0.32), bevel=0.01)
    for k in range(7):
        cone(material("spike", RED, 0.4), 0.14, 0.01, 0.5, (0.5 * math.cos(k * 1.05) * (k > 0), 0.5 * math.sin(k * 1.05) * (k > 0), 0.55), bevel=0)


def server():
    box(material("case", NAVY, 0.35), (1.6, 1.1, 2.5), (0, 0, 1.25), bevel=0.08)
    for k in range(4):
        box(material("unit", "#3b4f8f", 0.4), (1.36, 0.08, 0.46), (0, -0.55, 0.42 + 0.56 * k), bevel=0.04)
        for j in range(3):
            ball(material("light", (GREEN, YELLOW, TEAL)[(j + k) % 3], 0.3), 0.06, (-0.5 + 0.17 * j, -0.61, 0.42 + 0.56 * k))
        box(material("slot", DARK, 0.5), (0.5, 0.03, 0.08), (0.36, -0.6, 0.42 + 0.56 * k), bevel=0.01)


def compass():
    cylinder(material("rim", "#ffc93c", 0.2), 1.05, 0.24, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.07)
    cylinder(material("face", "#fff8e6", 0.5), 0.86, 0.27, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.02)
    def needle():
        slab(material("north", RED, 0.3), (0, -0.2, 1), [(-0.15, 0), (0, 0.72), (0.15, 0)], 0.08, 0.02)
        slab(material("south", BLUE, 0.3), (0, -0.2, 1), [(0.15, 0), (0, -0.72), (-0.15, 0)], 0.08, 0.02)
    move(made_by(needle), turned((0, 0, 1), 35, "Y"))


def world_map():
    for k in range(3):
        box(material("sheet", ("#fff1cf", "#f7e2b0", "#fff1cf")[k], 0.7), (0.88, 0.07, 1.8), (-0.86 + 0.86 * k, 0, 1), bevel=0.02).rotation_euler = (0, 0, 0.16 * (1 if k % 2 else -1))
    for x, z, shade in ((-0.8, 1.4, "#58b368"), (0.1, 0.75, "#58b368"), (0.85, 1.35, "#3d9be0")):
        ball(material("land", shade, 0.6), 0.3, (x, -0.06, z), squash=(1.1, 0.2, 0.8))
    tube(material("way", RED, 0.4), [(-0.9, -0.14, 0.6), (-0.5, -0.14, 0.95), (0, -0.14, 1.15), (0.5, -0.14, 1.05), (0.9, -0.14, 0.7)], 0.035)


def clock():
    cylinder(material("rim", ORANGE, 0.35), 1.05, 0.3, (0, 0, 1.1), rotation=(math.pi / 2, 0, 0), bevel=0.08)
    cylinder(material("face", "#ffffff", 0.5), 0.86, 0.33, (0, 0, 1.1), rotation=(math.pi / 2, 0, 0), bevel=0.02)
    for k in range(12):
        a = k * math.pi / 6
        ball(material("mark", NAVY, 0.4), 0.05, (0.7 * math.cos(a), -0.18, 1.1 + 0.7 * math.sin(a)))
    tube(material("hand", NAVY, 0.4), [(0, -0.2, 1.1), (0, -0.2, 1.68)], 0.045)
    tube(material("hand", RED, 0.4), [(0, -0.2, 1.1), (0.38, -0.2, 0.9)], 0.05)


def puzzle():
    mat = material("piece", TEAL, 0.35)
    box(mat, (1.5, 0.34, 1.5), (0, 0, 1), bevel=0.06)
    for x, z in ((0.88, 1), (0, 1.88)):
        cylinder(mat, 0.27, 0.34, (x, 0, z), rotation=(math.pi / 2, 0, 0), bevel=0.04)
    cylinder(material("gap", NAVY, 0.5), 0.27, 0.36, (-0.6, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.01)


def sun():
    ball(material("sun", "#ffd23f", 0.3), 0.72, (0, 0, 1.1))
    for k in range(10):
        a = k * math.pi / 5
        tube(material("ray", ORANGE, 0.4), [(0.92 * math.cos(a), 0, 1.1 + 0.92 * math.sin(a)), (1.22 * math.cos(a), 0, 1.1 + 1.22 * math.sin(a))], 0.08)


def tree():
    tube(material("trunk", "#8a5a34", 0.7), [(0, 0, 0), (0, 0, 1.0)], 0.16)
    for x, z, r in ((0, 1.75, 0.68), (-0.5, 1.35, 0.5), (0.5, 1.35, 0.5)):
        ball(material("leaves", "#58b368", 0.7), r, (x, 0, z))


def snail():
    ball(material("body", "#f0c48a", 0.5), 0.5, (0, 0, 0.3), squash=(2.1, 0.8, 0.55))
    ball(material("neck", "#f0c48a", 0.5), 0.32, (-1.0, 0, 0.7), squash=(0.9, 0.9, 1.4))
    for y in (-0.12, 0.12):
        tube(material("horn", "#f0c48a", 0.5), [(-1.05, y, 1.0), (-1.2, y * 1.6, 1.45)], 0.04)
        ball(material("eye", DARK, 0.3), 0.08, (-1.2, y * 1.6, 1.48))
    ball(material("shell", PURPLE, 0.35), 0.75, (0.2, 0, 1.0), squash=(1, 0.6, 1))
    tube(material("spiral", "#d9c4f2", 0.4), [(0.2 + 0.06 * a * math.cos(a), -0.47 + 0.012 * a * a * 0.5, 1.0 + 0.06 * a * math.sin(a)) for a in (k * 0.35 for k in range(27))], 0.04)


def bus():
    body = material("body", RED, 0.35)
    box(body, (2.6, 1.0, 1.3), (0, 0, 0.95), bevel=0.14)
    for k in range(4):
        box(material("window", "#bfe6f2", 0.2), (0.46, 0.05, 0.45), (-0.9 + 0.6 * k, -0.5, 1.2), bevel=0.03)
    for x in (-0.8, 0.8):
        cylinder(material("tyre", DARK, 0.6), 0.32, 0.25, (x, -0.42, 0.32), rotation=(math.pi / 2, 0, 0), bevel=0.05)
        cylinder(material("hub", GREY, 0.3), 0.15, 0.28, (x, -0.42, 0.32), rotation=(math.pi / 2, 0, 0), bevel=0.02)


def car():
    body = material("body", BLUE, 0.3)
    box(body, (2.6, 1.1, 0.62), (0, 0, 0.62), bevel=0.2)
    box(body, (1.45, 0.98, 0.62), (0.05, 0, 1.12), bevel=0.22)
    for x in (-0.3, 0.38):
        box(material("window", "#bfe6f2", 0.2), (0.54, 0.05, 0.36), (x, -0.49, 1.13), bevel=0.05)
    ball(material("lamp", YELLOW, 0.2), 0.12, (-1.27, -0.36, 0.68), squash=(0.5, 1, 1))
    for x in (-0.78, 0.8):
        cylinder(material("tyre", DARK, 0.6), 0.34, 0.28, (x, -0.45, 0.34), rotation=(math.pi / 2, 0, 0), bevel=0.06)
        cylinder(material("hub", GREY, 0.3), 0.16, 0.31, (x, -0.45, 0.34), rotation=(math.pi / 2, 0, 0), bevel=0.02)


def crown():
    gold = material("gold", "#ffc93c", 0.2)
    slab(gold, (0, 0, 0.9), [(-1.0, -0.5), (-1.15, 0.7), (-0.5, 0.1), (0, 0.95), (0.5, 0.1), (1.15, 0.7), (1.0, -0.5)], 0.3, 0.04)
    for x, z, shade in ((-1.15, 1.68, RED), (0, 1.95, BLUE), (1.15, 1.68, RED)):
        ball(material("gem", shade, 0.15), 0.14, (x, 0, z))


def trash():
    grey = material("bin", "#7c8fa3", 0.4)
    cone(grey, 0.6, 0.8, 1.6, (0, 0, 0.8), bevel=0.05)
    cylinder(grey, 0.9, 0.14, (0, 0, 1.7), bevel=0.05)
    tube(grey, arc((0, 0, 1.75), 0.22, 0, 180), 0.05)
    for x in (-0.32, 0, 0.32):
        tube(material("groove", "#5c6c7d", 0.5), [(x * 0.85, -0.66, 0.3), (x, -0.78, 1.4)], 0.035)


def layers():
    """A stack of see-through floors: many layers."""
    for k, shade in enumerate((ORANGE, TEAL, PURPLE, BLUE)):
        box(material("floor", shade, 0.35), (2.3, 1.5, 0.22), (0, 0, 0.2 + 0.55 * k), bevel=0.07)
        for x in (-0.7, 0, 0.7):
            ball(material("unit", WHITE, 0.3), 0.15, (x, -0.35, 0.38 + 0.55 * k))


def crumbs():
    for k in range(9):
        box(material("crumb", (BLUE, ORANGE, PURPLE, TEAL, PINK)[k % 5], 0.4), (0.36, 0.36, 0.36), (-1.1 + 0.55 * (k % 5) + 0.25 * (k // 5), 0.3 * (k // 5), 0.2 + 0.42 * (k // 5)), bevel=0.06).rotation_euler = (0, 0, 0.5 * k)


def valley_floor(t):
    """The way along the ground of the valley: x from -1.5 to 1.5."""
    return 0.25 + 0.72 * t * t


def valley():
    """A ball rolls down into a valley, a little less far each time."""
    shape = [(x / 10, valley_floor(x / 10)) for x in range(-16, 17)]
    slab(material("ground", "#58b368", 0.7), (0, 0.1, 0), [(-1.6, 0)] + shape + [(1.6, 0)], 1.0, 0.02)
    t = 0.12 if P.T is None else P.T
    x = -1.3 * math.cos(2 * math.pi * 1.5 * min(t / 0.72, 1)) * (1 - min(t / 0.72, 1)) ** 1.3
    if t > 0.9:                      # back up to the start, small and then large again
        x = -1.3 * (t - 0.9) / 0.1
    slope = 1.44 * x
    k = 1 / math.sqrt(1 + slope * slope)
    ball(material("ball", RED, 0.2), 0.24, (x - 0.24 * slope * k, -0.2, valley_floor(x) + 0.24 * k))


def broom():
    def one():
        tube(material("stick", "#b5733c", 0.5), [(0, 0, 0.9), (0, 0, 2.7)], 0.07)
        cone(material("brush", "#e8c252", 0.8), 0.62, 0.26, 0.85, (0, 0, 0.42), bevel=0.03)
        cylinder(material("band", RED, 0.5), 0.3, 0.16, (0, 0, 0.88), bevel=0.03)
        for x in (-0.3, -0.1, 0.1, 0.3):
            tube(material("straw", "#c99f35", 0.8), [(x, -0.42, 0.05), (x * 0.6, -0.27, 0.75)], 0.025)
    move(made_by(one), turned((0, 0, 1.2), 24, "Y"))


def spreadsheet():
    """A table: a coloured row of names on top, a column of answers at the end."""
    box(material("sheet", WHITE, 0.6), (2.9, 0.1, 2.3), (0, 0, 1.2), bevel=0.05)
    for r in range(5):
        for c in range(4):
            shade = NAVY if r == 0 else "#bfe8c9" if c == 3 else "#e3ecee"
            box(material("cell", shade, 0.6), (0.62, 0.05, 0.36), (-1.02 + 0.68 * c, -0.06, 2.05 - 0.43 * r), bevel=0.02)
            if r:
                box(material("value", GREEN if c == 3 else GREY, 0.6), (0.2 + 0.09 * ((r * 3 + c * 5) % 4), 0.03, 0.09), (-1.02 + 0.68 * c, -0.1, 2.05 - 0.43 * r), bevel=0.01)


def graphics_card():
    box(material("board", "#1f7a5c", 0.4), (3.0, 0.3, 1.45), (0, 0, 1.1), bevel=0.05)
    box(material("cover", NAVY, 0.35), (2.75, 0.3, 1.2), (0, -0.2, 1.14), bevel=0.1)
    for x in (-0.72, 0.72):
        cylinder(material("fan", "#3b4f8f", 0.4), 0.5, 0.08, (x, -0.36, 1.14), rotation=(math.pi / 2, 0, 0), bevel=0.02)
        for k in range(6):
            move(made_by(lambda: box(material("blade", "#9fb3e0", 0.4), (0.15, 0.05, 0.38), (x, -0.42, 1.14 + 0.24), bevel=0.02)), turned((x, 0, 1.14), 60 * k + 12, "Y"))
        ball(material("hub", TEAL, 0.3), 0.13, (x, -0.43, 1.14), squash=(1, 0.5, 1))
    for k in range(9):
        box(material("pin", "#ffc93c", 0.3), (0.12, 0.2, 0.2), (-0.9 + 0.2 * k, 0, 0.34), bevel=0.01)


def shield():
    shape = [(0, -1.15), (-0.62, -0.72), (-0.92, -0.1), (-0.95, 0.75), (-0.5, 0.82), (0, 1.05), (0.5, 0.82), (0.95, 0.75), (0.92, -0.1), (0.62, -0.72)]
    slab(material("rim", NAVY, 0.35), (0, 0, 1.2), shape, 0.24, 0.05)
    slab(material("face", BLUE, 0.35), (0, -0.08, 1.2), [(a * 0.82, b * 0.82) for a, b in shape], 0.22, 0.04)
    tube(material("tick", "#ffffff", 0.4), [(-0.36, -0.26, 1.2), (-0.08, -0.26, 0.9), (0.42, -0.26, 1.55)], 0.1)


def bolt():
    slab(material("bolt", YELLOW, 0.3), (0, 0, 1.2), [(0.2, 1.15), (-0.62, -0.1), (-0.08, -0.1), (-0.28, -1.15), (0.62, 0.22), (0.08, 0.22)], 0.32, 0.05)


def drop():
    water = material("water", "#3d9be0", 0.12)
    ball(water, 0.75, (0, 0, 0.85))
    cone(water, 0.68, 0.02, 1.25, (0, 0, 1.75), bevel=0.02)
    ball(material("glint", "#ffffff", 0.1), 0.12, (-0.28, -0.66, 1.05))


def camera():
    box(material("case", "#3b4a63", 0.4), (2.3, 0.8, 1.4), (0, 0, 0.8), bevel=0.14)
    box(material("top", "#3b4a63", 0.4), (0.8, 0.6, 0.32), (0, 0, 1.6), bevel=0.08)
    for r, y, shade in ((0.56, -0.5, GREY), (0.46, -0.62, NAVY), (0.27, -0.7, BLUE)):
        cylinder(material("lens", shade, 0.2), r, 0.2, (0, y, 0.82), rotation=(math.pi / 2, 0, 0), bevel=0.04)
    ball(material("button", RED, 0.3), 0.11, (0.8, 0, 1.52))


def snake():
    """A friendly snake, for the language Python."""
    skin = material("skin", "#4fb06d", 0.45)
    for k, (r, z) in enumerate(((0.95, 0.2), (0.75, 0.55), (0.52, 0.88))):
        tube(skin, [(r * math.cos(a), r * 0.75 * math.sin(a), z) for a in (i * math.pi / 16 for i in range(33))], 0.22 - 0.02 * k)
    tube(skin, [(0.45, -0.1, 0.9), (0.35, -0.3, 1.3), (0.05, -0.35, 1.6)], 0.17)
    ball(skin, 0.42, (-0.1, -0.4, 1.85), squash=(1.05, 1, 0.85))
    dark = material("eye", DARK, 0.2)
    for side in (-1, 1):
        ball(dark, 0.075, (-0.1 + side * 0.17, -0.76, 1.95))
    tube(material("tongue", RED, 0.4), [(-0.1, -0.8, 1.72), (-0.1, -1.0, 1.66)], 0.03)


MODELS = {f.__name__: f for f in (child, girl, writer, cat, cat_grey, cat_black, dog, dog_white, laptop, rules, knob, machine, speaker, target, dart, exam, gamepad, safe, check, cross, question,
                                  bulb, gold_star, flag, round_again, glass, cards, stairs, shades, disc, house, coin, notebook, boat, wolf, goat, horse, cabbage, hay, scales, shelf, book, library, key, padlock, eye, pie, apple, strawberry,
                                  forger, detective, doctor, nurse, shopper, scissors, globe, city, calculator, wrench, stop, hourglass, marble, funnel, phone, envelope, ruler, shop, bag, pit, server,
                                  compass, world_map, clock, puzzle, sun, tree, snail, bus, car, crown, trash, layers, crumbs, valley, broom, spreadsheet, graphics_card, shield, bolt, drop, camera, snake)}
MODELS.update(tower0=pegs(), tower1=pegs(0), tower2=pegs(0, 1), tower3=pegs(0, 1, 2), tower5=pegs(0, 1, 2, 3, 4), gear=cog(False), gear_cracked=cog(True),
              happy=face(YELLOW, 1), sad=face("#6fa8dc", -1), calm=face("#cfd8dc", 0), angry=face(RED, -1, True), iris_big=iris(PURPLE, 0.5), iris_mid=iris(BLUE, 0.4), iris_small=iris(PINK, 0.24))
MODELS.update(photo_cat=photo(cat), photo_dog=photo(dog), photo_cat_grey=photo(cat_grey), photo_dog_white=photo(dog_white))
# The dots of the stage are balls, one for each of its colours (see Stage.js).
for tone, shade in dict(teal="#1c9c94", orange=ORANGE, blue=BLUE, purple=PURPLE, pink="#d9447f", yellow=YELLOW, green=GREEN, red=RED, navy=NAVY, grey="#8c9ea2").items():
    MODELS[f"ball_{tone}"] = lambda shade=shade: ball(material("ball", shade, 0.28), 1.0, (0, 0, 1.15))
FLAT = ("knob", "target", "check", "cross", "question", "gold_star", "round_again", "glass", "exam", "rules", "shades", "coin", "key", "eye", "pie", "scissors", "wrench", "stop", "gear", "gear_cracked", "ruler", "compass", "clock", "puzzle", "crown", "valley", "scales", "spreadsheet", "graphics_card", "shield", "bolt")   # seen straight from the front

if __name__ == "__main__":
    for name in P.WANTED or MODELS:
        side = 0.0 if name == "knob" or name.startswith("ball_") else -0.7 if name in FLAT else -1.9
        scene = P.new_scene(size=900)
        MODELS[name]()
        if P.SHAPES:
            P.save_shape(name)
            continue
        P.light_and_camera(scene, target=(0, 0, 1.15), distance=10.5, height=1.15 if name == "knob" else 2.4, side=side, lens=70)
        P.render(scene, name)
        print("DONE", name, flush=True)
