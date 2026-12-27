"""The Professor, the mascot of Easy Learn AI, still and moving. Headless Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P make_professor.py -- OUT_DIR [name ...]
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P make_professor.py -- OUT_DIR --moving [name ...]

(or `python make_professor.py -- OUT_DIR ...` where the bpy package is installed)

The first writes one large picture of each pose, for the app icon. The second writes FRAMES small
pictures of each, NAME-00.png and on, that make a loop. make_app_icon.py turns both into the
files of the app. What each pose stands for is written in Mascot.js.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from make_mascots import ball, box, colour, cylinder, material, tube  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MOVING = "--moving" in args
SHAPES = "--shapes" in args  # write each pose as a 3D shape, pico_NAME.glb, and no picture
args = [a for a in args if a not in ("--moving", "--shapes")]
OUT = os.path.abspath(args[0]) if args else os.path.abspath("professor")
FRAMES = 24
TAU = 2 * math.pi


def about(pivot, turn):
    return Matrix.Translation(pivot) @ turn @ Matrix.Translation([-v for v in pivot])


def rot(degrees, axis):
    return Matrix.Rotation(math.radians(degrees), 4, axis)


class Group:
    """Collects what is made inside a `with` block, so that it can be moved as one."""
    def __enter__(self):
        self.before = set(bpy.data.objects)
        return self

    def __exit__(self, *_):
        self.parts = [o for o in bpy.data.objects if o not in self.before]

    def move(self, matrix):
        bpy.context.view_layer.update()
        for obj in self.parts:
            obj.matrix_world = matrix @ obj.matrix_world


def sheet(mat, rows, thick=0.0):
    """A smooth surface through a grid of points."""
    wide = len(rows[0])
    data = bpy.data.meshes.new("sheet")
    data.from_pydata([p for row in rows for p in row], [], [(i * wide + j, i * wide + j + 1, (i + 1) * wide + j + 1, (i + 1) * wide + j) for i in range(len(rows) - 1) for j in range(wide - 1)])
    obj = bpy.data.objects.new("sheet", data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    for polygon in data.polygons:
        polygon.use_smooth = True
    if thick:
        mod = obj.modifiers.new("thick", "SOLIDIFY")
        mod.thickness, mod.offset = thick, 0
    return obj


# ------------------------------------------------------------------ things he holds
def pencil(at, lean=20, long=1.0, thick=0.25, place=None):
    """A chunky pencil standing on `at`, point up, leaning to the right by `lean` degrees."""
    with Group() as whole:
        def ring(mat, r1, r2, tall, z, sides=48):
            bpy.ops.mesh.primitive_cone_add(vertices=sides, radius1=r1, radius2=r2, depth=tall, location=(0, 0, z + tall / 2))
            bpy.context.object.data.materials.append(mat)
        ring(material("rubber", "#ff7d92", 0.4), thick, thick, 0.24, -0.36)
        ring(material("band", "#c9d3da", 0.15), thick * 1.06, thick * 1.06, 0.12, -0.12)
        ring(material("paint", "#ff9a1f", 0.2), thick, thick, long, 0.0, sides=6)
        ring(material("wood", "#f6d9ae", 0.5), thick * 0.98, 0.075, 0.38, long)
        ring(material("lead", "#24356b", 0.3), 0.075, 0.0, 0.15, long + 0.38)
    if place:
        place(whole)
    else:
        whole.move(Matrix.Translation(at) @ rot(lean, "Y"))


def lift(t):
    """The curve of an open page: steep at the fold, highest a third of the way out, then falling."""
    return 0.3 * math.sin(math.pi * 0.86 * t ** 0.55)


def book(at, turning=None, size=1.0):
    """An open story book with curved pages, print, a picture and a ribbon. `turning` from 0 to 1
    carries one page over from the right to the left."""
    cover, paper = material("cover", "#ff5f4a", 0.3), material("paper", "#fff6e2", 0.7)
    edge, ink = material("page edges", "#e8d9b8", 0.8), material("print", "#7d8aa5", 0.7)
    wide, tall = 1.12, 0.66
    steps = [k / 16 for k in range(17)]
    with Group() as whole:
        for side in (-1, 1):
            box(cover, (wide + 0.1, 2 * tall + 0.16, 0.07), (side * (wide + 0.1) / 2, 0, -0.05), bevel=0.03)
            sheet(paper, [[(side * wide * t, y, lift(t) + 0.02) for t in steps] for y in (-tall, tall)])
            for y in (-tall, tall):   # the thickness of the pages, seen from below and above
                sheet(edge, [[(side * wide * t, y, z * (lift(t) + 0.02)) for t in steps] for z in (0, 1)])
            sheet(edge, [[(side * wide, y, z * (lift(1) + 0.02)) for y in (-tall, tall)] for z in (0, 1)])
            for row in range(6):
                if side == 1 and row < 3:
                    continue          # the right page has a picture at the top
                y, end = 0.46 - row * 0.185, (0.62 if row == 5 else 0.88)
                tube(ink, [(side * wide * t if side == 1 else side * wide * (1.04 - t), y, lift(t if side == 1 else 1.04 - t) + 0.035) for t in (0.16 + (end - 0.16) * k / 10 for k in range(11))], 0.024)
        # the picture: a little sun over a hill
        mid = 0.52
        ball(material("sun", "#ffb52e", 0.4), 0.16, (wide * mid, 0.36, lift(mid) + 0.03), squash=(1, 1, 0.3))
        ball(material("hill", "#35c7bd", 0.4), 0.3, (wide * mid, 0.08, lift(mid) + 0.0), squash=(1.15, 0.42, 0.25))
        box(cover, (0.14, 2 * tall + 0.16, 0.1), (0, 0, -0.06), bevel=0.04)
        tube(material("ribbon", "#7a5cff", 0.4), [(0.02, 0.3, 0.05), (0.02, -tall, 0.07), (0.05, -tall - 0.16, -0.02), (0.02, -tall - 0.36, -0.06)], 0.032)
        if turning is not None and 0 < turning < 1:
            swing, bend = math.pi * turning, 0.35 * math.sin(math.pi * turning)
            sheet(paper, [[(wide * t * math.cos(swing + bend * (0.5 - t)), y, 0.06 + wide * t * math.sin(swing + bend * (0.5 - t)) * 0.9) for t in steps] for y in (-tall, tall)], thick=0.012)
    whole.move(Matrix.Translation(at) @ rot(44, "X") @ Matrix.Scale(size, 4))


# The notepad: four lines of writing and a tick, and the way the pencil takes over them.
LINES = [(-0.36, 0.34), (-0.36, 0.3), (-0.36, 0.36)]      # where each line begins and ends


def writing(t):
    """How much of each line is written at a moment, the tick, and where the pencil's point is."""
    done, point = [], None
    for k, (a, b) in enumerate(LINES):
        part = min(1, max(0, (t - 0.05 - 0.2 * k) / 0.17))
        done.append(part)
        if 0 < part < 1 or (part == 0 and point is None):
            point = (a + (b - a) * part, 0.22 - 0.2 * k + 0.03 * math.sin(part * 40))
    tick = min(1, max(0, (t - 0.66) / 0.1))
    if point is None:
        point = (0.02, -0.36) if tick < 0.35 else (0.02 + 0.26 * tick, -0.4 + 0.2 * tick)
    return done, tick, point


def notepad(at, t):
    """A pad with rings at the top, held so that he can read it: we see its back, and the pencil
    going to and fro above it. When the page is full it goes over the top, and there we see what
    he wrote. Returns the place of the pencil's point in the scene."""
    done, tick, point = writing(t)
    if t > 0.8:
        done, tick = [0, 0, 0], 0     # the full page is on its way, a clean one is underneath
    back, paper = material("back", "#e0457b", 0.35), material("paper", "#fffaf0", 0.7)
    ink = material("ink", "#24356b", 0.5)

    def written(done, tick, y):
        for k, ((a, b), part) in enumerate(zip(LINES, done)):
            if part > 0.03:
                n = max(2, int(24 * part))
                tube(ink, [(a + (b - a) * part * i / (n - 1), y, 0.22 - 0.2 * k + 0.028 * math.sin(part * i / (n - 1) * 40)) for i in range(n)], 0.024)
        if tick > 0.05:
            mark = [(-0.1, -0.34), (0.02, -0.44), (0.28, -0.2)]
            tube(material("tick", "#1f8a5b", 0.4), [(p, y - 0.005, q) for p, q in (mark if tick > 0.6 else mark[:2])], 0.045)

    # Made with the paper towards us, and turned round at the end.
    with Group() as whole:
        box(back, (1.06, 0.08, 1.24), (0, 0.02, 0), bevel=0.05)
        box(paper, (0.94, 0.05, 1.08), (0, -0.04, -0.04), bevel=0.02)
        for k in range(6):
            tube(material("ring", "#aebfc6", 0.2), [(-0.35 + 0.14 * k, 0.07 * math.cos(a) - 0.02, 0.58 + 0.08 * math.sin(a)) for a in (i * TAU / 16 for i in range(17))], 0.016)
        # a small Pico on the back
        box(material("body", "#35c7bd"), (0.66, 0.05, 0.54), (0, 0.07, -0.06), bevel=0.14)
        box(paper, (0.52, 0.05, 0.36), (0, 0.09, -0.06), bevel=0.11)
        for x in (-0.12, 0.12):
            ball(material("dark", "#10262a", 0.1), 0.05, (x, 0.12, -0.01), squash=(1, 0.5, 1.2))
        tube(ink, [(0.09 * math.sin(a), 0.12, -0.1 - 0.05 * math.cos(a)) for a in (i * math.pi / 12 - math.pi / 2.4 for i in range(11))], 0.018)
        for x in (-0.36, 0.36):
            ball(material("gold", "#ffc93c"), 0.08, (x, 0.07, -0.06), squash=(0.6, 0.5, 1))
        written(done, tick, -0.075)
        if t > 0.8:                   # over the top it goes, and away
            turn = min(1, (t - 0.8) / 0.16)
            with Group() as page:
                box(paper, (0.94, 0.012, 1.08), (0, -0.09, -0.04), bevel=0)
                written([1, 1, 1], 1, -0.11)
            small = 1 - 0.75 * max(0, turn - 0.6) / 0.4
            page.move(Matrix.Translation((1.15 * turn, 0.3 * turn, 0.7 * turn ** 0.7)) @ about((0, -0.06, 0.5), rot(-165 * turn, "X") @ Matrix.Scale(small, 4)))
    place = Matrix.Translation(at) @ rot(12, "Z") @ rot(24, "X") @ rot(180, "Z")
    whole.move(place)
    return place @ Vector((point[0], -0.09, point[1]))


def spanner(at, lean=14):
    steel = material("steel", "#aebfc6", 0.15)
    with Group() as whole:
        tube(steel, [(0, 0, -0.25), (0, 0, 0.75)], 0.09)
        tube(steel, [(0.27 * math.sin(a), 0, 1.0 - 0.27 * math.cos(a)) for a in (math.radians(d) for d in range(-140, 141, 10))], 0.085)
    whole.move(Matrix.Translation(at) @ rot(lean, "Y"))


def chart(at, t):
    """A small board with three bars that grow, one after another, and start again."""
    x, y, z = at
    with Group() as whole:
        box(material("frame", "#24356b", 0.3), (1.0, 0.09, 0.84), (0, 0, 0), bevel=0.06)
        box(material("board", "#ffffff", 0.5), (0.88, 0.04, 0.72), (0, -0.05, 0), bevel=0.04)
        for k, (shade, full) in enumerate((("#ff8a3d", 0.26), ("#ffc93c", 0.4), ("#35c7bd", 0.56))):
            grown = min(1, max(0, (t * 1.35 - 0.22 * k) / 0.45)) if t < 0.9 else 1 - (t - 0.9) / 0.1 * 0.9
            tall = 0.06 + (full - 0.06) * grown
            box(material("bar", shade, 0.35), (0.18, 0.05, tall), (-0.26 + 0.26 * k, -0.08, -0.3 + tall / 2), bevel=0.02)
    whole.move(Matrix.Translation(at) @ rot(-7, "Y") @ rot(-14, "Z"))


# ------------------------------------------------------------------ the Professor
def head(blink=0.0, gaze=(0, 0), mouth="smile", eye=1.0):
    body, face = material("body", "#35c7bd"), material("face", "#fffaf2", 0.12)
    navy, gold, dark = material("navy", "#24356b", 0.3), material("gold", "#ffc93c"), material("dark", "#10262a", 0.1)
    box(body, (2.0, 1.55, 1.6), (0, 0, 1.7), bevel=0.5, rounds=2)
    box(face, (1.6, 0.16, 1.08), (0, -0.76, 1.7), bevel=0.3, rounds=1)
    for x in (-0.37, 0.37):
        ball(dark, 0.14 * eye, (x + gaze[0], -0.86, 1.82 + gaze[1]), squash=(1, 0.45, 1.2 * (1 - 0.88 * blink)))
        if blink < 0.5:
            ball(material("glint", "#ffffff", 0.05, glow=1.5), 0.042 * eye, (x + gaze[0] + 0.05, -0.926, 1.89 + gaze[1]))
        tube(navy, [(x + 0.31 * math.cos(a), -0.97, 1.81 + 0.31 * math.sin(a)) for a in (i * math.pi / 16 for i in range(34))], 0.04)
        ball(material("cheek", "#ff8fa3", 0.4), 0.1, (x * 1.57, -0.86, 1.45), squash=(1, 0.3, 0.7))
    tube(navy, [(-0.07, -0.97, 1.84), (0.07, -0.97, 1.84)], 0.035)
    if mouth == "smile":
        tube(navy, [(0.22 * math.sin(a), -0.87, 1.42 - 0.1 * math.cos(a)) for a in (i * math.pi / 18 - math.pi / 2.4 for i in range(16))], 0.035)
    elif mouth == "small":
        tube(navy, [(-0.09, -0.87, 1.35), (0.1, -0.87, 1.38)], 0.035)
    elif mouth == "wavy":
        tube(navy, [(-0.2 + 0.4 * k / 16, -0.87, 1.34 + 0.035 * math.sin(k / 16 * 3 * math.pi)) for k in range(17)], 0.033)
    else:                    # open: talking or cheering. The upper half is hidden, which leaves a laugh
        ball(material("mouth", "#a3324f", 0.4), 0.2, (0, -0.85, 1.42), squash=(1.05, 0.2, {"open": 1.0, "half": 0.55}[mouth]))
        ball(material("tongue", "#ff8fa3", 0.5), 0.1, (0, -0.875, 1.42 - {"open": 0.15, "half": 0.08}[mouth]), squash=(1.1, 0.2, 0.5))
        box(face, (0.5, 0.12, 0.2), (0, -0.88, 1.52), bevel=0.02)
        tube(navy, [(-0.23, -0.93, 1.425), (0.23, -0.93, 1.425)], 0.022)
    for side in (-1, 1):
        cylinder(gold, 0.24, 0.22, (side * 1.1, 0, 1.7), rotation=(0, math.pi / 2, 0), bevel=0.06)


def shoulders():
    navy = material("navy", "#24356b", 0.3)
    for side in (-1, 1):
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.24, depth=0.42, location=(side * 0.2, -0.6, 0.76), rotation=(0, side * -math.pi / 2, 0))
        bpy.context.object.data.materials.append(navy)
        for polygon in bpy.context.object.data.polygons:
            polygon.use_smooth = True
    ball(material("gold", "#ffc93c"), 0.1, (0, -0.64, 0.76))
    box(material("body", "#35c7bd"), (1.3, 1.05, 0.75), (0, 0, 0.42), bevel=0.28, rounds=1)


def arm(side, hand, elbow=None):
    body = material("body", "#35c7bd")
    start = (side * 0.45, 0, 0.55)
    elbow = elbow or (side * 1.0, -0.12, (start[2] + hand[2]) / 2 - 0.1)
    path = [Vector(start).lerp(Vector(elbow), k / 8).lerp(Vector(elbow).lerp(Vector(hand), k / 8), k / 8) for k in range(9)]  # a soft bend
    tube(body, [tuple(p) for p in path], 0.1)
    ball(body, 0.2, hand)


REST = (-1.28, -0.25, 0.25)


def pose(name, t):
    """Builds one moment of a pose. `t` runs from 0 to 1 and joins up with itself."""
    s, c = math.sin(TAU * t), math.cos(TAU * t)
    blink = 1.0 if 0.7 < t < 0.8 else 0.0
    nod, lean, rise, grow = 0.0, 0.0, 0.0, 1.0     # of the head: forwards, sideways, up, size

    with Group() as top:
        if name == "point":
            head(blink)
            lean = 2 * s
        elif name == "wave":
            head(blink, mouth="open")
            lean = 4 * s
        elif name == "read":
            turning = (t - 0.45) / 0.5 if 0.45 < t < 0.95 else None
            head(blink=1.0 if 0.2 < t < 0.27 else 0.0, mouth="open")
            lean = 2.5 * s
        elif name == "close":
            head(blink, mouth="open")
            lean = -3 + 2 * s
        elif name == "look":
            head(blink, gaze=(0.045, -0.04))
            lean = 3 + 1.5 * s
        elif name == "note":
            _, _, eye = writing(t)
            head(1.0 if 0.88 < t < 0.95 else 0.0, gaze=(-0.05 - 0.05 * eye[0], -0.09), mouth="smile")
            lean, nod = -5, 9
        elif name == "idea":
            head(blink, mouth="open", gaze=(0, 0.03))
            rise = 0.05 * max(0, s)
            on = 0.5 - 0.5 * math.cos(TAU * t)          # how brightly the bulb is lit
            size = 1 + 0.12 * on
            cylinder(material("neck", "#5c6b70", 0.3), 0.14, 0.22, (0, 0, 2.56))
            ball(material("bulb", "#ffd23f", 0.05, glow=0.25 + 0.75 * on), 0.36 * size, (0, 0, 3.0), squash=(1, 1, 1.12))
            ray = material("ray", "#ffd23f", 0.2, glow=0.8)
            for k in range(5):
                a, far = math.pi * (0.1 + 0.2 * k), 0.6 + 0.12 * on
                if on > 0.15:
                    tube(ray, [(far * math.cos(a), 0, 3.0 + far * math.sin(a)), ((far + 0.26 * on) * math.cos(a), 0, 3.0 + (far + 0.26 * on) * math.sin(a))], 0.045)
        elif name == "build":
            head(blink)
            gold = material("hat", "#ffc93c")
            ball(gold, 0.98, (0, 0, 2.36), squash=(1, 0.86, 0.62))
            cylinder(gold, 1.12, 0.09, (0, -0.1, 2.38), bevel=0.04)
            box(material("ridge", "#ffb01f"), (0.26, 1.45, 0.16), (0, 0, 2.93), bevel=0.07)
            lean = 2.5 * s
        elif name == "cap":
            head(blink, mouth="open")
            hop = 0.32 * max(0, math.sin(TAU * t))      # the cap flies up a little and lands again
            cloth, gold = material("cap", "#24356b", 0.75, coat=0), material("tassel", "#ffc93c")
            with Group() as cap:
                box(cloth, (1.25, 1.25, 0.34), (0, 0, 2.52), bevel=0.12, rounds=1)
                box(cloth, (1.75, 1.75, 0.1), (0, 0, 2.76), bevel=0.03, rotation=(0, 0, math.pi / 4))
                ball(gold, 0.09, (0, 0, 2.84))
                tube(gold, [(0, 0, 2.84), (0.62, -0.62, 2.82), (0.78 + 0.1 * c, -0.78, 2.3 + 0.5 * hop)], 0.025)
                ball(gold, 0.09, (0.78 + 0.1 * c, -0.78, 2.22 + 0.5 * hop), squash=(1, 1, 1.6))
            cap.move(Matrix.Translation((0, 0, hop)) @ about((0, 0, 2.45), rot(17, "X")))
        elif name == "think":
            head(blink, gaze=(0.06, 0.07), mouth="small")
            lean = 4
            for k in range(3):   # three dots that light up one after another
                lit = 1.0 if int(t * 4) % 4 > k else 0.0
                ball(material("thought", "#7a5cff" if lit else "#c9c2f2", 0.2), 0.1 + 0.05 * lit, (0.55 + 0.42 * k, 0, 2.85 + 0.12 * k))
        elif name == "oops":
            head(blink, mouth="wavy", gaze=(0.02 * s, -0.03), eye=0.85)
            lean = 5 * s
            drop = t if t < 0.8 else None               # a drop of sweat runs down
            if drop is not None:
                ball(material("sweat", "#7cc8ff", 0.05), 0.15, (0.86, -0.98, 2.3 - 0.65 * drop), squash=(0.8, 0.6, 1.3))
    top.move(Matrix.Translation((0, 0, rise)) @ about((0, 0, 1.0), rot(lean, "Y") @ rot(nod, "X") @ Matrix.Scale(grow, 4)))

    shoulders()
    if name == "point":
        swing = 9 * s
        hand = (1.34 + 0.05 * s, -0.36, 1.1 + 0.06 * c)
        arm(1, hand)
        pencil((hand[0] + 0.06, hand[1] - 0.14, hand[2] + 0.06), lean=20 + swing)
        arm(-1, REST)
    elif name == "wave":
        arm(1, (1.42 + 0.2 * s, -0.3, 1.42 - 0.05 * abs(s)), elbow=(1.12, -0.1, 0.5))
        arm(-1, REST)
    elif name == "read":
        book((0, -1.2, 0.12), turning, size=0.8)
        for side in (-1, 1):
            arm(side, (side * 1.04, -1.08, 0.02), elbow=(side * 1.0, -0.4, 0.0))
    elif name == "look":
        chart((1.12, -1.0, 0.98), t)
        arm(1, (1.12, -0.86, 0.42), elbow=(1.0, -0.3, 0.25))
        arm(-1, REST)
    elif name == "close":
        arm(1, (1.42 + 0.05 * s, -0.55, 0.95 + 0.1 * c), elbow=(1.05, -0.2, 0.3))
        arm(-1, REST)
    elif name == "idea":
        for side in (-1, 1):
            arm(side, (side * (1.34 + 0.04 * s), -0.3, 1.1 + 0.18 * max(0, s)))
    elif name == "note":
        tip = notepad((-0.42, -1.55, 0.2), t)
        lift = 0.12 if t > 0.8 or t < 0.04 else 0.0       # off the paper while the sheet turns
        tip = tip + Vector((0.05 * lift, lift, 0.6 * lift))
        lean = Vector((0.62, 0.2, 0.75)).normalized()      # from the point towards the rubber
        pencil((0, 0, 0), lean=0, long=0.72, thick=0.16, place=lambda whole: whole.move(Matrix.Translation(tip) @ Vector((0, 0, -1)).rotation_difference(lean).to_matrix().to_4x4() @ Matrix.Translation((0, 0, -(0.72 + 0.53)))))
        grip = tip + lean * 0.62
        arm(1, tuple(grip), elbow=(1.35, -0.7, 0.2))
        arm(-1, (-1.0, -1.6, 0.02), elbow=(-1.2, -0.6, 0.0))
    elif name == "build":
        turn = 22 * s
        arm(1, (1.32, -0.36, 1.0 + 0.08 * s))
        spanner((1.32, -0.42, 1.05 + 0.08 * s), lean=14 + turn)
        arm(-1, REST)
    elif name == "cap":
        for side in (-1, 1):
            arm(side, (side * 1.36, -0.3, 1.0 + 0.3 * max(0, s)))
        for k, shade in enumerate(("#ff5f8f", "#7a5cff", "#ffc93c", "#3f8cff", "#ff8a3d", "#4fc46a", "#ff5f8f", "#3f8cff")):
            fall = (t + k * 0.29) % 1                   # confetti, each piece at its own moment
            with Group() as piece:
                box(material("confetti", shade, 0.4), (0.15, 0.03, 0.1), (0, 0, 0), bevel=0.01)
            piece.move(Matrix.Translation(((-1.75, 1.75, -1.35, 1.4, -1.95, 1.95, -1.55, 1.6)[k], 0.3, 3.5 - 2.6 * fall)) @ rot(360 * fall + 40 * k, "Y") @ rot(200 * fall, "X"))
    elif name == "think":
        arm(1, (0.42, -0.98, 0.98 + 0.03 * s), elbow=(1.15, -0.55, 0.3))
        arm(-1, REST)
    elif name == "oops":
        for side in (-1, 1):
            arm(side, (side * 1.3, -0.35, 0.72 + 0.06 * s))


# name: (the moment that makes the best still, height the camera looks at, lens)
POSES = {
    "point": (0.0, 1.45, 60), "wave": (0.25, 1.45, 60), "read": (0.0, 1.25, 60), "close": (0.0, 1.45, 60), "look": (0.6, 1.45, 60),
    "idea": (0.5, 1.75, 52), "build": (0.0, 1.6, 58), "cap": (0.0, 1.75, 50), "think": (0.9, 1.6, 58), "note": (0.8, 1.25, 60), "oops": (0.25, 1.45, 60),
}


def shoot(name, t, path, size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = samples, True
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.85, 0.93, 1.0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
    scene.world = world
    pose(name, t)
    _, high, lens = POSES[name]
    bpy.ops.object.empty_add(location=(0, 0, high))
    aim = bpy.context.object
    bpy.ops.object.camera_add(location=(-1.4, -11.5, high + 1.2))
    camera = bpy.context.object
    camera.data.lens = lens * 1.28
    lamps = [((-4, -6, 7), 1250, 5), ((5, -5, 3), 420, 6), ((2, 6, 6), 700, 3)]
    things = [camera]
    for at, power, wide in lamps:
        bpy.ops.object.light_add(type="AREA", location=at)
        bpy.context.object.data.energy, bpy.context.object.data.size = power, wide
        things.append(bpy.context.object)
    for thing in things:
        track = thing.constraints.new("TRACK_TO")
        track.target, track.track_axis, track.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = camera
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for wanted in args[1:] or POSES:
        if SHAPES:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            pose(wanted, POSES[wanted][0])
            bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, f"pico_{wanted}.glb"), export_format="GLB", export_apply=True, export_cameras=False, export_lights=False, export_yup=True)
        elif MOVING:
            for k in range(FRAMES):
                shoot(wanted, k / FRAMES, os.path.join(OUT, f"{wanted}-{k:02d}.png"), 400, 16)
        else:
            shoot(wanted, POSES[wanted][0], os.path.join(OUT, f"{wanted}.png"), 1400, 64)
        print("WROTE", wanted, flush=True)
