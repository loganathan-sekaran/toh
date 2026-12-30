"""The films on the stage of the lessons: an idea shown at work, made headless with Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/make_films.py -- OUT_DIR [name ...]

Writes the pictures of each film, NAME-00.png and on, into OUT_DIR. scripts/trim_films.py turns them
into the files of the app. Every film begins and ends the same, so that it can go round.
Shapes, light and colours are those of make_pictures.py and make_models.py.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import make_models as M  # noqa: E402
import make_pictures as P  # noqa: E402
from make_models import DARK, GREEN, NAVY, RED, arc, cone  # noqa: E402
from make_pictures import BLUE, GREY, ORANGE, PINK, PURPLE, TEAL, WHITE, YELLOW, ball, box, cylinder, made_by, magnifier, material, move, slab, tube, turned  # noqa: E402
from mathutils import Matrix  # noqa: E402

PALE, WIRE = "#d5dfe0", "#b9c9cc"


def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def part(start, end):
    """How far the time is between two moments of the loop, from 0 to 1, starting and ending gently."""
    return smooth((P.T - start) / (end - start))


def bump(at, wide=0.1):
    """1 at a moment of the loop, 0 away from it."""
    return max(0, math.cos(math.pi / 2 * min(1, abs(P.T - at) / wide)))


def mix(a, b, t):
    """A colour between two."""
    t = min(1, max(0, t))
    return "#" + "".join(f"{round(int(a[i:i + 2], 16) * (1 - t) + int(b[i:i + 2], 16) * t):02x}" for i in (1, 3, 5))


def between(a, b, t):
    return tuple(p + (q - p) * t for p, q in zip(a, b))


def shifted(build, x=0, y=0, z=0, size=1, turn=0):
    """Builds something, then sizes it, turns it (degrees, facing the viewer) and puts it in its place."""
    move(made_by(build), Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(turn), 4, "Y") @ Matrix.Scale(size, 4))


def paint(name, shade, rough=0.35):
    return material(name, shade, rough)


# ---- networks

def neuron():
    """Three inputs run into a neuron. It adds them up and sends on one answer."""
    heart, out = (0.3, 0, 1.3), (2.5, 0, 1.3)
    wire = paint("wire", WIRE, 0.5)
    for z, shade, wide, spark in ((2.45, ORANGE, 0.09, 0.2), (1.3, PINK, 0.045, 0.12), (0.15, PURPLE, 0.065, 0.16)):
        start = (-2.1, 0, z)
        tube(wire, [start, heart], wide)      # some count more than others
        ball(paint("input", shade), 0.33 * (1 + 0.15 * bump(0.02, 0.08)), start)
        if 0.04 < P.T < 0.4:
            ball(paint("spark", shade, 0.2), spark, between(start, heart, part(0.04, 0.4)))
    tube(wire, [heart, out], 0.075)
    full = part(0.3, 0.45) * (1 - part(0.6, 0.72))
    ball(paint("neuron", mix(TEAL, YELLOW, 0.75 * full)), 0.72 * (1 + 0.16 * full), heart)
    if 0.55 < P.T < 0.85:
        ball(paint("spark", YELLOW, 0.2), 0.2, between(heart, out, part(0.55, 0.85)))
    ball(paint("answer", mix("#7fc8a4", GREEN, bump(0.88, 0.12))), 0.4 * (1 + 0.22 * bump(0.88, 0.12)), out)


LAYERS = ((-2.1, 3, ORANGE), (0, 4, TEAL), (2.1, 2, YELLOW))


def net(back):
    """Numbers run forward through the layers, or blame runs back."""
    def build():
        places = [[(x, 0, 1.6 + (k - (n - 1) / 2) * 0.9) for k in range(n)] for x, n, _ in LAYERS]
        wire = paint("wire", WIRE, 0.5)
        for left, right in zip(places, places[1:]):
            for a in left:
                for b in right:
                    tube(wire, [a, b], 0.022)
        for layer, (column, (_, _, shade)) in enumerate(zip(places, LAYERS)):
            lit = bump(0.1 + 0.36 * (2 - layer if back else layer), 0.12)
            for spot in column:
                ball(paint("node", mix(shade, RED if back else WHITE, (0.85 if back else 0.35) * lit)), 0.32 * (1 + 0.3 * lit), spot)
        for leg in range(2):
            start, end = 0.12 + 0.36 * leg, 0.44 + 0.36 * leg
            if start < P.T < end:
                a, b = (places[2 - leg], places[1 - leg]) if back else (places[leg], places[leg + 1])
                for p in a:
                    for q in b:
                        ball(paint("spark", RED if back else YELLOW, 0.2), 0.09, between(p, q, part(start, end)))
    return build


def relay():
    """A note is handed from one step to the next, and each step reads one letter."""
    for k, letter in enumerate("tige"):
        x, lit = -2.4 + 1.6 * k, bump(0.12 + 0.22 * k, 0.13)
        shifted(lambda: P.block(mix(BLUE, ORANGE, lit), letter, 0, size=0.95), x=x, z=0.05 * lit, size=0.72)
        ball(paint("step", mix(TEAL, YELLOW, 0.7 * lit)), 0.5 * (1 + 0.14 * lit), (x, 0, 1.75))
        if k < 3:
            tube(paint("wire", WIRE), [(x + 0.45, 0.1, 1.75), (x + 1.15, 0.1, 1.75)], 0.06)
    leg = min(3, P.T / 0.22)
    step = min(3, math.floor(leg) + (smooth((leg % 1 - 0.55) / 0.45) if leg < 3 else 0))
    if P.T < 0.95:
        shifted(M.envelope, x=-2.4 + 1.6 * step, y=-0.62, z=1.5 + 0.55 * abs(math.sin(math.pi * step)), size=0.26)


SEVEN = ("00000000", "01111110", "00000110", "00001100", "00011000", "00110000", "00110000", "00000000")


def convolve():
    """A window of three by three goes over the picture. Where the stroke fits, the new picture lights up."""
    side, stops = 0.3, [(r, c) for r in (0, 1, 3, 5) for c in (0, 1, 3, 5)]
    time = P.T * 17
    here = min(15, int(time))
    ink, paper = paint("ink", DARK, 0.5), paint("paper", WHITE, 0.6)
    for r, line in enumerate(SEVEN):
        for c, v in enumerate(line):
            box(ink if v == "1" else paper, (side * 0.94, 0.12, side * 0.94), (-2.9 + side * c, 0, 2.35 - side * r), bevel=0.02)
    r, c = between(stops[here], stops[min(15, here + 1)], smooth((time - here - 0.55) / 0.45))
    x, z = -2.9 + side * (c + 1), 2.35 - side * (r + 1)
    frame = paint("window", ORANGE, 0.3)
    for dx, dz, w, h in ((0, 0.48, 1.06, 0.1), (0, -0.48, 1.06, 0.1), (0.48, 0, 0.1, 1.06), (-0.48, 0, 0.1, 1.06)):
        box(frame, (w, 0.16, h), (x + dx, -0.2, z + dz), bevel=0.03)
    for k, (r, c) in enumerate(stops):
        fit = sum(SEVEN[r + i][c + j] == "1" for i in range(3) for j in range(3)) / 6
        shade = mix("#eef4f4", ORANGE, fit) if k <= here and P.T < 0.97 else PALE
        box(paint("answer", shade, 0.5), (0.5, 0.12, 0.5), (0.85 + 0.55 * (k % 4), 0, 2.15 - 0.55 * (k // 4)), bevel=0.05)


# ---- learning

def hollow(x):
    return 0.2 + 0.62 * x * x


def ground():
    slab(paint("ground", "#58b368", 0.7), (0, 0.1, 0), [(-1.9, 0)] + [(x / 10, hollow(x / 10)) for x in range(-19, 20)] + [(1.9, 0)], 1.0, 0.02)


def leap():
    """Steps that are too big: the ball jumps over the lowest point and lands higher every time."""
    ground()
    places = (-0.45, 0.75, -1.1, 1.45, -1.8, 2.6)
    leg = P.T / 0.9 * 5
    if leg < 5:
        k, t = int(leg), leg % 1
        rest = lambda v: min(3.4, hollow(v) + 0.24)
        ball(paint("ball", RED, 0.2), 0.24, (places[k] + (places[k + 1] - places[k]) * t, -0.2, rest(places[k]) * (1 - t) + rest(places[k + 1]) * t + (0.6 + 0.25 * k) * math.sin(math.pi * t)))


def crawl():
    """Steps that are too small: after the same time the ball has hardly moved."""
    ground()
    step = int(P.T * 8)
    x = -1.65 + 0.05 * step
    ball(paint("ball", RED, 0.2), 0.24, (x + 0.2, -0.2, hollow(x) + 0.13))


def fitting():
    """A line turns until it runs close to the dots, and the misses shrink."""
    g = part(0.1, 0.6) * (1 - part(0.88, 1.0))
    slope, middle = -0.25 + 0.75 * g, 1.75 - 0.35 * g
    for x, off in ((-2.2, 0.18), (-1.4, -0.2), (-0.5, 0.16), (0.4, -0.22), (1.3, 0.2), (2.2, -0.1)):
        z = 1.4 + 0.5 * x + off
        tube(paint("miss", RED), [(x, 0.05, z), (x, 0.05, middle + slope * x)], 0.045)
        ball(paint("dot", ORANGE), 0.19, (x, -0.05, z))
    tube(paint("line", TEAL), [(-2.7, 0, middle - slope * 2.7), (2.7, 0, middle + slope * 2.7)], 0.085)


GROUPS = (((-2.0, 2.3), (-1.5, 2.6), (-1.7, 1.8), (-1.1, 2.1), (-2.3, 1.85)), ((1.4, 2.5), (2.0, 2.2), (1.7, 1.75), (2.3, 2.65), (1.2, 2.0)), ((-0.4, 0.5), (0.2, 0.85), (0.6, 0.35), (0.0, 0.15), (0.45, 1.05)))


def grouping():
    """Every dot takes the colour of the nearest flag, then every flag moves to the middle of its dots."""
    shades = (BLUE, ORANGE, PURPLE)
    dots, flags, rounds = [d for g in GROUPS for d in g], [(-0.7, 1.75), (0.5, 2.3), (0.35, 1.45)], []
    for _ in range(3):
        own = [min(range(3), key=lambda k: math.dist(d, flags[k])) for d in dots]
        then = [tuple(sum(d[i] for d, o in zip(dots, own) if o == k) / max(1, own.count(k)) for i in (0, 1)) for k in range(3)]
        rounds.append((flags, own, then))
        flags = then
    k = min(2, int(P.T / 0.3))
    start, own, then = rounds[k]
    said, turn, slide = rounds[k - 1][1] if k else None, (P.T - 0.3 * k) / 0.08, part(0.3 * k + 0.13, 0.3 * k + 0.27)
    box(paint("board", "#f1f6f6", 0.8), (5.6, 0.1, 3.3), (0, 0.35, 1.45), bevel=0.04)
    for i, d in enumerate(dots):
        ball(paint("dot", mix(shades[said[i]] if said else "#9fb3b6", shades[own[i]], turn)), 0.2, (d[0], 0.12, d[1]))
    for i in range(3):
        x, z = between(start[i], then[i], slide)
        tube(paint("pole", DARK), [(x, -0.2, z), (x, -0.2, z + 0.62)], 0.035)
        slab(paint("cloth", shades[i]), (x + 0.03, -0.2, z + 0.48), [(0, 0.17), (0.42, 0), (0, -0.17)], 0.07, 0.01)
        ball(paint("foot", DARK), 0.06, (x, -0.2, z))


def aiming():
    """Three throws. Each miss tells how to throw better, and the third hits the middle."""
    M.target()
    for k, (x, z) in enumerate(((-0.95, 1.95), (0.55, 0.65), (0.0, 1.1))):
        start = 0.05 + 0.27 * k
        if start < P.T < 0.96:
            t = min(1, (P.T - start) / 0.17)
            at = between((2.6, -2.2, 2.6), (x, -0.25, z), t)
            shifted(M.dart, x=at[0], y=at[1], z=at[2] + 0.5 * math.sin(math.pi * t), size=0.75)
            if t >= 1 and k < 2:
                tube(paint("miss", YELLOW, 0.3), [(x, -0.32, z), (0, -0.32, 1.1)], 0.04)


def bending():
    """A straight border cannot fence off the middle group. It bends until it does."""
    g = part(0.12, 0.55) * (1 - part(0.88, 1))
    for x, z in ((-0.4, 1.5), (0.2, 1.75), (0.45, 1.25), (-0.1, 1.05), (0.0, 1.4)):
        ball(paint("blue", BLUE), 0.19, (x, 0, z))
    for k in range(9):
        a = k * 2 * math.pi / 9 + 0.2
        ball(paint("orange", ORANGE), 0.19, (2.1 * math.cos(a), 0, 1.4 + 1.45 * math.sin(a)))
    points = []
    for k in range(41):
        a = math.pi / 2 - (k / 40 - 0.5) * 2 * math.pi       # from below, over the top, and back
        ring, flat = (1.15 * math.cos(a), 1.4 + 0.95 * math.sin(a)), (-2.6 + 5.2 * k / 40, 0.72)
        x, z = between(flat, ring, g)
        points.append((x, -0.15, z))
    tube(paint("border", NAVY), points, 0.07)


def spreading():
    """The square beside the star becomes good first, then the one before it, back to the start."""
    for k in range(5):
        lit = part(0.1 + 0.15 * (4 - k), 0.24 + 0.15 * (4 - k)) * (1 - part(0.92, 1))
        tall = 0.3 + 0.36 * lit * (0.5 + 0.14 * k)
        box(paint("square", mix(PALE, GREEN, lit * (0.4 + 0.15 * k)), 0.5), (0.94, 1.1, tall), (-2.5 + 1.05 * k, 0, tall / 2), bevel=0.06)
    shifted(M.gold_star, x=2.9, z=0.1 + 0.08 * math.sin(2 * math.pi * P.T), size=0.62)


# ---- puzzles and games

def solving():
    """The whole tower of three discs, in its seven moves."""
    wood = paint("wood", "#e9c79a", 0.7)
    box(wood, (6.4, 1.7, 0.24), (0, 0, 0.12), bevel=0.07)
    for x in (-2.1, 0, 2.1):
        cylinder(wood, 0.08, 1.9, (x, 0, 1.1), bevel=0.03)
    pegs, step, held = [[0, 1, 2], [], []], P.T * 8, None
    for k, (a, b) in enumerate(((0, 2), (0, 1), (2, 1), (0, 2), (1, 0), (1, 2), (0, 2))):
        if step >= k + 1:
            pegs[b].append(pegs[a].pop())
        elif step > k:
            held = (pegs[a].pop(), a, b, step - k)
            break
    high = lambda n: 0.42 + 0.34 * n
    disc = lambda size, x, z: cylinder(paint("disc", P.DISCS[(4, 2, 0)[size]], 0.4), (0.92, 0.7, 0.48)[size], 0.32, (x, 0, z), bevel=0.1)
    for p, stack in enumerate(pegs):
        for n, size in enumerate(stack):
            disc(size, -2.1 + 2.1 * p, high(n))
    if held:
        size, a, b, t = held
        up, over, down = smooth(t / 0.3), smooth((t - 0.3) / 0.35), smooth((t - 0.65) / 0.3)
        low, land = high(len(pegs[a])), high(len(pegs[b]))
        disc(size, -2.1 + 2.1 * (a + (b - a) * over), low + (2.35 - low) * up + (land - 2.35) * down)


def lookahead():
    """Every move has answers. All are tried in the head, and then the best way is taken."""
    root, kids = (-2.4, 0, 1.5), [(-0.2, 0, z) for z in (2.75, 1.5, 0.25)]
    done = part(0.72, 0.82) * (1 - part(0.95, 1))
    for i, kid in enumerate(kids):
        good = done if i == 1 else 0
        tube(paint("way", mix(WIRE, GREEN, good)), [root, kid], 0.03 + 0.05 * good)
        ball(paint("move", mix(TEAL, GREEN, good)), 0.29 * (1 + 0.2 * good), kid)
        for j, up in enumerate((0.38, 0, -0.38)):
            k, best, end = i * 3 + j, i == 1 and j == 0, (2.2, 0, kid[2] + up)
            seen, good, known = bump(0.08 + 0.07 * k, 0.07), done if best else 0, 0.08 + 0.07 * k < P.T < 0.97
            tube(paint("way", mix(WIRE, GREEN, good)), [kid, end], 0.022 + 0.05 * good)
            worth = GREEN if best else ("#f0b7ae", "#f3d9a0")[(k * 5) % 2]
            ball(paint("end", mix(worth if known else PALE, YELLOW, seen)), 0.17 * (1 + 0.5 * seen + 0.4 * good), end)
    ball(paint("now", ORANGE), 0.4, root)


FOUR = ((-0.28, -0.28), (0.28, 0.28), (-0.28, 0.28), (0.28, -0.28))


def dice():
    """Two dice are thrown."""
    for x, shade, late, pips in ((-0.85, YELLOW, 0.0, FOUR), (0.85, TEAL, 0.12, (*FOUR[:2], (0, 0)))):
        t = min(1, max(0, (P.T - 0.05 - late) / 0.55))

        def die():
            bpy.ops.mesh.primitive_cube_add(size=1.15, location=(0, 0, 0))
            P.finish(bpy.context.object, paint("die", shade), 0.14, smooth=False)
            for q in range(4):
                def face():
                    for a, b in pips if q % 2 == 0 else (*FOUR, (0, 0)):
                        ball(paint("pip", DARK), 0.1, (a, -0.58, b), squash=(1, 0.5, 1))
                move(made_by(face), Matrix.Rotation(math.pi / 2 * q, 4, "X"))
        spin = 2 * math.pi * smooth(t)
        move(made_by(die), Matrix.Translation((x + 0.25 * math.sin(math.pi * t), 0, 0.6 + 1.5 * math.sin(math.pi * t))) @ Matrix.Rotation(spin, 4, "X") @ Matrix.Rotation(0.3 + (spin if x < 0 else -spin), 4, "Z"))


def toss():
    """A coin is thrown up and turns over."""
    t = min(1, max(0, (P.T - 0.05) / 0.7))
    move(made_by(M.coin), Matrix.Translation((0, 0, 1.7 * math.sin(math.pi * t))) @ turned((0, 0, 1), 720 * smooth(t), "X"))


# ---- words and machines

def guessing():
    """A picture goes in, the dials turn, and an answer comes out."""
    shifted(M.machine, size=0.86)
    g = part(0.02, 0.32)
    if g < 1:
        shifted(M.photo(M.cat), x=-3.4 + 1.7 * g, y=0.3, z=0.35 + 0.4 * g, size=0.55 * (1 - 0.75 * part(0.18, 0.32)))
    out = part(0.55, 0.78)
    if 0.55 < P.T < 0.97:
        shifted(lambda: P.block(GREEN, "cat", 0, width=1.6, size=0.72), x=1.6 + 1.25 * out, y=0.1, z=0.55, size=0.3 + 0.38 * out)


def sorting():
    """Letters come one by one, and each goes to the pile it belongs to."""
    for z, shade in ((2.05, GREEN), (0.15, RED)):
        def tray():
            box(paint("tray", shade), (1.9, 1.2, 0.14), (0, 0, 0), bevel=0.05)
            for y in (-0.6, 0.6):
                box(paint("tray", shade), (1.9, 0.1, 0.4), (0, y, 0.2), bevel=0.03)
            box(paint("tray", shade), (0.1, 1.2, 0.4), (0.95, 0, 0.2), bevel=0.03)
        shifted(tray, x=2.1, z=z)
        for n in range(2):
            shifted(M.envelope, x=2.0 - 0.1 * n, y=0.3 - 0.2 * n, z=z + 0.12 + 0.1 * n, size=0.46)
    ball(paint("judge", mix(TEAL, YELLOW, 0.7 * max(bump(0.22, 0.08), bump(0.72, 0.08)))), 0.55, (-0.6, 0.2, 1.5))
    t = P.T * 2 % 1
    if t < 0.94:
        goal, judge = (2.0, 0.1, 2.3 if P.T < 0.5 else 0.4), (-0.6, -0.5, 1.1)
        x, y, z = between((-3.2, -0.3, 1.1), judge, smooth(t / 0.4)) if t < 0.5 else between(judge, goal, smooth((t - 0.5) / 0.44))
        shifted(M.envelope, x=x, y=y, z=z, size=0.42)


def cutting():
    """Scissors cut a long word into its pieces."""
    one, two, shut = part(0.22, 0.34), part(0.5, 0.62), 1 - part(0.9, 1)
    x = -2.45
    for text, wide, shade, off, free in (("un", 1.2, BLUE, -0.34 * one, one), ("break", 2.05, ORANGE, 0.1 * (one - two), one), ("able", 1.65, PURPLE, 0.34 * two, two)):
        P.block(mix("#8fa3b8", shade, free * shut), text, x + wide / 2 + off * shut, z=0.55, width=wide - 0.02, size=0.66)
        x += wide
    cut = max(bump(0.24, 0.13), bump(0.52, 0.13))

    def blades():
        for side in (-1, 1):
            def half():
                tube(paint("blade", "#aebcc6", 0.15), [(0, 0, 0), (0, 0, -1.25)], 0.08)
                tube(paint("grip", ORANGE), arc((side * 0.3, 0, 0.75), 0.3, 0, 360, 24), 0.09)
                tube(paint("grip", ORANGE), [(0, 0, 0), (side * 0.16, 0, 0.5)], 0.08)
            move(made_by(half), Matrix.Rotation(math.radians(side * 22 * (1 - cut)), 4, "Y"))
        ball(paint("screw", NAVY), 0.09, (0, -0.08, 0))
    shifted(blades, x=-1.28 + 2.1 * part(0.34, 0.42) * (1 - part(0.85, 1)), y=-0.75, z=2.5 - 0.95 * cut)


def searching():
    """A glass looks along the shelves, and the book that fits comes out."""
    M.library()
    g, out = part(0.05, 0.5), part(0.55, 0.72) * (1 - part(0.9, 1))
    shifted(lambda: box(paint("found", YELLOW), (0.36, 0.55, 0.95), (0, 0, 0.48), bevel=0.04), x=0.52, y=-0.1 - out, z=1.37 + 0.12 * out, size=1 + 0.35 * out)
    if out < 0.05 and P.T < 0.95:
        magnifier((-0.9 + 1.45 * abs(math.sin(math.pi * 1.5 * g)), -1.15, 0.75 + 1.05 * g), 0.62)


def forging():
    """The forger hands over a coin. The detective looks closely, and sees through it."""
    shifted(M.forger, x=-2.0, size=0.95)
    shifted(M.detective, x=2.0, size=0.95)
    g, caught = part(0.05, 0.42), part(0.6, 0.68) * (1 - part(0.93, 1))
    shifted(M.coin, x=-1.0 + 1.9 * g, y=-0.8, z=0.15 + 0.5 * math.sin(math.pi * g), size=0.4)
    if caught > 0.02:
        shifted(M.cross, x=0.9, y=-1.1, z=0.55 - 0.42 * caught, size=0.42 * caught)


def unlocking():
    """The key that fits goes in, and the lock opens."""
    g, up = part(0.08, 0.4) * (1 - part(0.9, 1)), part(0.5, 0.65) * (1 - part(0.88, 0.98))
    tube(paint("bow", GREY, 0.2), [(0.5, 0, 1.1 + 0.3 * up)] + arc((1.0, 0, 1.6 + 0.3 * up), 0.5, 180, 0) + [(1.5, 0, 1.1)], 0.13)
    box(paint("case", mix(YELLOW, GREEN, 0.7 * up)), (1.6, 0.6, 1.25), (1.0, 0, 0.62), bevel=0.14)
    shifted(M.key, x=-2.0 + 1.55 * g, y=-0.1, z=-0.1, size=0.72)


def weighing(happy=1, sad=-2):
    """Words are put on a balance, and it tips to the heavier side."""
    first, second, gone = part(0.08, 0.25), part(0.42, 0.58), 1 - part(0.9, 1)
    metal, tip = paint("metal", "#ffc93c", 0.2), math.radians((13 * happy * first + 13.5 * sad * second) * gone)
    cylinder(paint("foot", NAVY), 0.7, 0.2, (0, 0, 0.1), bevel=0.06)
    tube(metal, [(0, 0, 0.2), (0, 0, 2.6)], 0.09)
    ends = [(side * 1.75 * math.cos(tip), 2.5 + side * 1.75 * math.sin(tip)) for side in (-1, 1)]      # the first pan goes down for happy
    tube(metal, [(ends[0][0], 0, ends[0][1]), (ends[1][0], 0, ends[1][1])], 0.075)
    ball(metal, 0.16, (0, 0, 2.62))
    for (x, z), count, shade, sign, size in ((ends[0], first, GREEN, f"+{happy}", 0.5 + 0.18 * happy), (ends[1], second, RED, str(sad), 0.5 - 0.18 * sad)):
        for dx in (-0.6, 0.6):
            tube(paint("string", GREY), [(x, 0, z), (x + dx, 0, z - 1.15)], 0.022)
        cone(metal, 0.45, 0.78, 0.2, (x, 0, z - 1.24), bevel=0.04)
        if count > 0 and gone > 0.02:
            shifted(lambda: P.block(shade, sign, 0, size=0.75), x=x, z=z - 1.12 + 1.5 * (1 - count), size=size * gone)


def shaking():
    """The words of a sentence fall into a bag, and their order is lost."""
    shifted(M.bag, turn=7 * math.sin(6 * math.pi * P.T) * (1 if 0.5 < P.T < 0.84 else 0), size=0.95)
    for k, (text, shade) in enumerate((("the", GREY), ("food", BLUE), ("was", GREY), ("great", GREEN))):
        t = min(1, max(0, (P.T - 0.03 - 0.1 * k) / 0.17))
        if t < 1:
            x, y, z = between((-2.4 + 1.6 * k, 0, 3.35), (0, 0.1, 1.9), t * t)
            shifted(lambda: P.block(shade, text, 0, width=1.6, size=0.62), x=x, y=y, z=z, size=0.62 * (1 - 0.45 * t))


def turning():
    """A dial is turned a little, the error is looked at, and the dial is turned again."""
    turns, tall, time = (0, 28, 52, 68, 74), (1.0, 0.68, 0.4, 0.2, 0.12), P.T * 4.2
    k = min(3, int(time))
    s, end = smooth((time - k) / 0.45), part(0.94, 1)
    angle = (turns[k] + (turns[k + 1] - turns[k]) * s) * (1 - end)
    error = (tall[k] + (tall[k + 1] - tall[k]) * s) * (1 - end) + end
    shifted(lambda: move(made_by(M.knob), turned((0, 0, 1), angle, "Y")), x=-1.4, z=0.25)
    box(paint("rail", PALE, 0.6), (0.8, 0.4, 2.5), (1.4, 0.1, 1.25), bevel=0.08)
    box(paint("error", mix(GREEN, RED, error * 1.3)), (0.66, 0.5, 2.4 * error), (1.4, -0.05, 0.05 + 1.2 * error), bevel=0.06)


def measuring():
    """A ruler is held to a leaf of the flower, and then to another."""
    M.iris(PURPLE, 0.5)()
    g, h = part(0.12, 0.35) * (1 - part(0.9, 1)), part(0.5, 0.7) * (1 - part(0.9, 1))
    shifted(M.ruler, x=1.5 - 0.6 * g - 0.5 * h, y=-0.7, z=1.75 - 1.0 * h, size=0.42, turn=90 * (1 - h))


def writing():
    """A word is guessed and put at the end, and then the next."""
    x = -2.9
    for k, (text, wide) in enumerate((("the", 1.15), ("cat", 1.15), ("sat", 1.15), ("down", 1.6))):
        start = 0.05 + 0.27 * (k - 1)
        if k == 0 or start < P.T < 0.96:
            down = smooth((P.T - start) / 0.17) if k else 1
            shifted(lambda: P.block(mix(ORANGE, BLUE, part(start + 0.17, start + 0.24) if k else 1), text, 0, width=wide, size=0.62), x=x + wide / 2, z=1.6 * (1 - down))
        x += wide + 0.18


def clockwork():
    """The hands of a clock go round."""
    cylinder(paint("rim", ORANGE), 1.05, 0.3, (0, 0, 1.1), rotation=(math.pi / 2, 0, 0), bevel=0.08)
    cylinder(paint("face", "#ffffff", 0.5), 0.86, 0.33, (0, 0, 1.1), rotation=(math.pi / 2, 0, 0), bevel=0.02)
    for k in range(12):
        a = k * math.pi / 6
        ball(paint("mark", NAVY), 0.05, (0.7 * math.cos(a), -0.18, 1.1 + 0.7 * math.sin(a)))
    for shade, far, a in ((NAVY, 0.4, 0.9), (RED, 0.62, 2 * math.pi * P.T)):
        tube(paint("hand", shade), [(0, -0.2, 1.1), (far * math.sin(a), -0.2, 1.1 + far * math.cos(a))], 0.05)


def gears():
    """Two wheels that turn each other."""
    for x, way in ((-1.02, 1), (1.02, -1)):
        move(made_by(M.cog(False)), Matrix.Translation((x, 0, 0)) @ turned((0, 0, 1.1), way * 45 * P.T + (22.5 if way < 0 else 0), "Y"))


# ---- training and measuring

def batches():
    """An epoch: the examples go into the machine batch by batch, and after each batch the dial turns a little."""
    shades, back = (BLUE, ORANGE, PURPLE), 1 - part(0.93, 1)
    done = sum(part(0.2 + 0.3 * k, 0.26 + 0.3 * k) for k in range(3)) * back
    box(paint("tray", PALE, 0.6), (1.9, 0.5, 0.1), (-2.35, 0, 0.0), bevel=0.04)
    for k, shade in enumerate(shades):
        start = 0.02 + 0.3 * k
        for n in range(3):
            home, mouth = (-2.95 + 0.6 * n, 0, 2.05 - 0.8 * k), (0.25, 0, 1.2)
            into, out = part(start + 0.02 * (2 - n), start + 0.13 + 0.02 * (2 - n)), part(start + 0.2, start + 0.28)
            used = out * back                      # it comes back paler, because it was used
            if into < 1 or out > 0:
                x, y, z = between(home, mouth, into) if out == 0 else home
                size = 0.48 * (1 - 0.6 * into if out == 0 else out)
                box(paint("example", mix(shade, "#dfe9ea", 0.72 * used)), (size, size, size), (x, y - 0.1, z + 0.35 * math.sin(math.pi * into) * (out == 0)), bevel=0.08 * size / 0.48)
    busy = max(bump(0.18 + 0.3 * k, 0.07) for k in range(3))

    def engine():
        box(paint("case", mix(TEAL, YELLOW, 0.45 * busy)), (2.1, 1.1, 2.1), (0, 0, 1.05), bevel=0.2)
        cone(paint("mouth", ORANGE), 0.46, 0.28, 0.4, (-1.2, 0, 1.05), rotation=(0, math.pi / 2, 0), bevel=0.05)
        shifted(lambda: move(made_by(M.knob), turned((0, 0, 1), 55 * done, "Y")), y=-0.55, z=0.5, size=0.68)
    shifted(engine, x=1.75, z=0.1)
    for k in range(3):                             # one lamp for each iteration, and all of them are an epoch
        lit = min(1, max(0, done - k)) if back == 1 else back
        ball(paint("lamp", mix(PALE, GREEN, lit)), 0.2 * (1 + 0.35 * bump(0.24 + 0.3 * k, 0.05) + 0.4 * bump(0.9, 0.05)), (1.05 + 0.7 * k, 0, 2.62))


def loss_at(t, valid):
    """The height of a loss curve: training falls on, validation turns up again after the middle."""
    low = 0.35 + 2.2 * math.exp(-4.2 * t)
    return low + (0.22 + 2.9 * max(0, t - 0.42) ** 1.6 if valid else -0.1)


def drifting():
    """Two losses fall together. Then one rises again, and at its lowest point a flag is put up."""
    axis = paint("axis", GREY)
    tube(axis, [(-2.8, 0, 2.9), (-2.8, 0, 0), (2.9, 0, 0)], 0.06)
    seen, best, thin = min(1, P.T / 0.72), 0.51, 1 - part(0.93, 1)
    for valid, shade in ((False, BLUE), (True, ORANGE)):
        steps = max(2, round(60 * seen))
        points = [(-2.6 + 5.2 * k / 60, -0.05 - 0.1 * valid, loss_at(k / 60, valid)) for k in range(steps + 1)]
        tube(paint("loss", shade), points, 0.075 * thin + 0.001)
        ball(paint("loss", shade), 0.16 * thin + 0.001, points[-1])
    up = part(best * 0.72 + 0.03, best * 0.72 + 0.15) * thin
    if up > 0:
        x, z = -2.6 + 5.2 * best, loss_at(best, True)
        ball(paint("best", GREEN), 0.23 * up, (x, -0.2, z))
        tube(paint("pole", GREEN), [(x, -0.2, z), (x, -0.2, z + 1.75 * up + 0.01)], 0.05)
        if up > 0.5:
            wide = 0.95 * (up - 0.5) * 2
            slab(paint("flag", GREEN), (x, -0.2, z + 1.75 * up - 0.3), [(0, 0.3), (wide, 0), (0, -0.3)], 0.08, 0.02)


def letter(spam):
    """A mail: spam is dark with a warning, a good one is light."""
    box(paint("paper", PURPLE if spam else "#fff8e6", 0.6), (2.3, 0.14, 1.5), (0, 0, 1), bevel=0.05)
    slab(paint("flap", "#6b3a9c" if spam else "#f0d9a8", 0.6), (0, -0.09, 1), [(-1.12, 0.72), (1.12, 0.72), (0, -0.15)], 0.06, 0.02)
    if spam:
        P.words(paint("ink", YELLOW), "!", (0, -0.17, 0.95), 1.25).data.extrude = 0.06
    else:
        ball(paint("seal", PINK), 0.2, (0, -0.14, 0.92), squash=(1, 0.4, 1))


def mailing():
    """Mails go through a filter. The upper row was called spam, the lower row was let through. Two boxes are right, two are mistakes."""
    boxes = ((0.55, 1.75, GREEN, True), (2.35, 1.75, RED, False), (0.55, 0.0, ORANGE, True), (2.35, 0.0, TEAL, False))
    order, k, t = (0, 3, 1, 2), min(3, int(P.T * 4)), P.T * 4 % 1
    for n, (x, z, shade, spam) in enumerate(boxes):
        lit = bump((order.index(n) + 0.86) / 4, 0.045)

        def bin_():
            tone = paint("bin", mix(shade, WHITE, 0.45 * lit))
            box(tone, (1.55, 0.9, 0.1), (0, 0, 0.05), bevel=0.03)
            box(tone, (1.55, 0.1, 0.62), (0, -0.45, 0.31), bevel=0.03)
            box(tone, (1.55, 0.1, 1.2), (0, 0.45, 0.6), bevel=0.03)
            for side in (-0.74, 0.74):
                box(tone, (0.1, 0.9, 0.62), (side, 0, 0.31), bevel=0.03)
            for stroke in ([(-0.17, 0.3), (-0.05, 0.17), (0.19, 0.46)],) if n in (0, 3) else ([(-0.15, 0.16), (0.15, 0.46)], [(-0.15, 0.46), (0.15, 0.16)]):
                tube(paint("mark", "#ffffff"), [(a, -0.53, b) for a, b in stroke], 0.045)
        shifted(bin_, x=x, z=z)
        if order.index(n) < k or (order.index(n) == k and t > 0.88):
            shifted(lambda: letter(spam), x=x, y=0.05, z=z + 0.05, size=0.5 * (1 - part(0.97, 1)))
    sure = bump((k + 0.42) / 4, 0.05)
    cone(paint("filter", mix(TEAL, YELLOW, 0.6 * sure)), 0.2, 0.75, 0.95, (-1.5, 0, 1.75), bevel=0.05)
    cylinder(paint("filter", mix(TEAL, YELLOW, 0.6 * sure)), 0.2, 0.6, (-1.5, 0, 1.05))
    if t <= 0.88:
        x, z, _, spam = boxes[order[k]]
        if t < 0.35:
            at, size = between((-3.0, -0.3, 2.6), (-1.5, 0, 2.0), smooth(t / 0.35)), 0.42 - 0.2 * smooth((t - 0.2) / 0.15)
        else:
            g = smooth((t - 0.42) / 0.46)
            at, size = between((-1.5, -0.5, 0.75), (x, -0.1, z + 0.35), g), 0.22 + 0.26 * g
            at = (at[0], at[1], at[2] + 0.75 * math.sin(math.pi * g))
        if t < 0.35 or t > 0.42:
            shifted(lambda: letter(spam), x=at[0], y=at[1], z=at[2], size=size)


SCORED = ((-2.55, False), (-2.0, False), (-1.45, False), (-0.9, False), (-0.35, True), (0.2, False), (0.75, True), (1.3, True), (1.85, True), (2.4, True))


def sliding():
    """A gate slides over the scores. What lies beyond it is lifted up as a yes. The signs under the mistakes turn red."""
    gate = -1.15 + 2.2 * P.there()
    box(paint("rail", NAVY, 0.4), (5.9, 0.75, 0.4), (0, 0, -0.14), bevel=0.05)
    for x, yes in SCORED:
        up = smooth((x - gate + 0.12) / 0.24)
        wrong = 1 - up if yes else up
        box(paint("sign", mix("#a9dcc3", RED, wrong)), (0.42, 0.12, 0.26), (x, -0.4, -0.14), bevel=0.04)
        tube(paint("lift", GREY), [(x, 0, 0.1), (x, 0, 0.3 + 1.0 * up)], 0.05)
        ball(paint("case", ORANGE if yes else BLUE), 0.25, (x, 0, 0.4 + 1.05 * up))
    post = paint("gate", GREEN)
    for y in (-0.55, 0.55):
        tube(post, [(gate, y, -0.3), (gate, y, 2.3)], 0.06)
    tube(post, [(gate, -0.55, 2.3), (gate, 0.55, 2.3)], 0.06)
    shifted(lambda: slab(post, (0, 0, 0), [(-0.3, 0.4), (0.3, 0.4), (0, 0)], 0.16, 0.03), x=gate, y=-0.55, z=2.35)


def comparing(other, second, fits):
    """Two faces are turned into numbers, and the two lists are laid side by side."""
    def build():
        first, end = (0.9, 0.45, 0.7, 0.3), 1 - part(0.93, 1)
        together = part(0.5, 0.64) * end
        for side, who, list_ in ((-1, M.girl, first), (1, other, second)):
            shifted(who, x=side * 2.25, z=0.25, size=0.92)
            if 0.03 < P.T < 0.43:                  # a line of light runs down the face
                z = 2.25 - 1.35 * part(0.03, 0.43)
                tube(paint("light", GREEN, 0.2), [(side * 2.25 - 0.62, -0.75, z), (side * 2.25 + 0.62, -0.75, z)], 0.035)
            for k, v in enumerate(list_):
                grown = part(0.12 + 0.08 * k, 0.22 + 0.08 * k) * end
                if grown > 0.02:
                    long, z = v * grown, 2.05 - 0.48 * k
                    close = 0.98 - 0.5 * together          # the lists move towards each other
                    x = side * (close + 0.02)
                    same = abs(v - (second if side < 0 else first)[k]) < 0.15
                    shade = mix((BLUE, ORANGE, PURPLE, TEAL)[k], GREEN if same else RED, 0.85 * part(0.62, 0.7) * end)
                    tube(paint("number", shade), [(x - side * 0.44, -0.2, z), (x - side * 0.44 + side * long * 0.88, -0.2, z)], 0.18)
        sign = part(0.68, 0.8) * end
        if sign > 0.02:
            shifted(M.check if fits else M.cross, y=-0.2, z=2.45, size=0.5 * sign)
    return build


def spoofing():
    """A photo is held up to the camera, and it is refused. The living face is let in."""
    k, t = (0, P.T * 2) if P.T < 0.5 else (1, P.T * 2 - 1)
    come, found = smooth(t / 0.3) * (1 - smooth((t - 0.86) / 0.14)), smooth((t - 0.56) / 0.12) * (1 - smooth((t - 0.86) / 0.12))
    shade = GREEN if k else RED
    shifted(M.camera, x=2.15, z=0.75, size=0.85, turn=0)
    ball(paint("lamp", mix(PALE, shade, found)), 0.22 * (1 + 0.4 * found), (2.15, -0.1, 2.75))
    tube(paint("leg", NAVY), [(2.15, 0, 0), (2.15, 0, 0.8)], 0.1)
    cylinder(paint("leg", NAVY), 0.55, 0.12, (2.15, 0, 0.06), bevel=0.04)
    x = -2.1 + 0.5 * come
    if come > 0.02:
        if k:
            shifted(M.girl, x=x + 0.2, size=1.1 * come)
        else:
            shifted(M.forger, x=x - 0.55, y=0.5, size=1.05 * come)
            shifted(M.photo(M.girl), x=x + 0.75, y=-1.0, z=0.05, size=0.62 * come)
    if 0.32 < t < 0.6:                             # the camera looks for depth
        z = 1.85 - 1.1 * abs(math.sin(math.pi * (t - 0.32) / 0.28))
        tube(paint("light", YELLOW, 0.2), [(1.75, -0.8, 1.45), (x + (0.85 if k else 1.35), -1.1, z)], 0.03)
    if found > 0.02:
        shifted(M.check if k else M.cross, x=0.55, y=-0.8, z=1.2, size=0.62 * found)


# ---- making new things

def denoising():
    """Noise becomes a picture, and the picture is spoiled again."""
    P.snow(part(0.06, 0.6) * (1 - part(0.8, 0.98)))


def painting():
    """Two words go into the machine, and a picture of them comes out."""
    shifted(M.machine, size=0.72)
    for k, (text, wide, shade) in enumerate((("orange", 2.6, ORANGE), ("cat", 1.7, BLUE))):
        g = part(0.02 + 0.13 * k, 0.24 + 0.13 * k)
        if g < 1:
            shifted(lambda: P.block(shade, text, 0, width=wide, size=0.72), x=-2.45 + 1.15 * g, y=0.05, z=1.35 - 1.0 * k + (0.45 - 1.35 + 1.0 * k) * g, size=0.46 * (1 - 0.75 * part(0.16 + 0.13 * k, 0.24 + 0.13 * k)))
    out = part(0.52, 0.74)
    if 0.52 < P.T < 0.97:
        shifted(M.photo(M.cat), x=1.3 + 1.15 * out, y=-0.1 - 0.4 * out, z=0.65 - 0.5 * out, size=0.14 + 0.5 * out)


def soundwave():
    """A speaker sends out sound, and the sound is a row of numbers."""
    shifted(M.speaker, x=-2.2, z=0.1, size=0.9 * (1 + 0.03 * math.sin(6 * math.pi * P.T)))
    for k in range(13):
        tall = 0.12 + 0.95 * abs(math.sin(2 * math.pi * (P.T - k / 13) + 0.4 * k)) * (0.45 + 0.55 * abs(math.sin(0.9 * k + 0.5)))
        tube(paint("wave", mix(TEAL, PURPLE, k / 12)), [(-0.75 + 0.31 * k, 0, 1.25 - tall), (-0.75 + 0.31 * k, 0, 1.25 + tall)], 0.1)


def frames():
    """The pictures of a video run by. A ball flies through them, and in one picture it has the wrong colour."""
    box(paint("strip", NAVY, 0.4), (6.5, 0.16, 2.3), (0, 0.1, 1.4), bevel=0.06)
    run = 4 * P.T
    for k in range(-1, 6):
        x, n = -3.3 + 1.65 * (k - run % 1) + 0.82, (k + int(run)) % 4
        low, high = max(x - 0.75, -3.15), min(x + 0.75, 3.15)      # cut off where the strip ends
        if high - low < 0.05:
            continue
        wrong = n == 2
        box(paint("sky", "#bfe6f2", 0.6), (high - low, 0.12, 1.4), ((low + high) / 2, -0.02, 1.4), bevel=0.04)
        box(paint("grass", "#8fd19e", 0.6), (high - low, 0.13, 0.3), ((low + high) / 2, -0.03, 0.86), bevel=0.02)
        at = x - 0.42 + 0.28 * n
        if abs(at) > 2.85:
            continue
        ball(paint("ball", BLUE if wrong else RED), 0.24, (at, -0.2, 1.2 + 0.55 * math.sin(math.pi * (n + 0.5) / 4)))
        if wrong and x < 2.6:
            shifted(M.cross, x=x + 0.42, y=-0.3, z=1.65, size=0.2)
    for k in range(-1, 24):
        x = -3.45 + 0.33 * (k - (5 * run) % 1)
        for z in (0.4, 2.4):
            if abs(x) < 3.1:
                box(paint("hole", WHITE, 0.6), (0.15, 0.05, 0.12), (x, 0.0, z), bevel=0.02)


def checking():
    """Two pictures that look alike. A glass goes over them: one was taken, the other was made."""
    one, two, end = part(0.26, 0.34), part(0.66, 0.74), 1 - part(0.93, 1)
    for x, seen, good in ((-1.65, one, True), (1.65, two, False)):
        shifted(M.photo(M.dog), x=x, size=0.9)
        if seen * end > 0.02:
            if good:
                shifted(M.camera, x=x - 0.75, y=-0.7, z=2.0, size=0.4 * seen * end)
                shifted(M.check, x=x + 0.75, y=-0.7, z=2.05, size=0.42 * seen * end)
            else:
                shifted(lambda: move(made_by(M.cog(False)), turned((0, 0, 1.1), 90 * P.T, "Y")), x=x - 0.75, y=-0.7, z=1.85, size=0.42 * seen * end)
                shifted(M.question, x=x + 0.75, y=-0.7, z=2.0, size=0.45 * seen * end)
    g = part(0.38, 0.52) * (1 - part(0.86, 1))
    magnifier((-1.65 + 3.3 * g + 0.25 * math.sin(4 * math.pi * P.T), -1.5, 1.15 + 0.2 * math.cos(4 * math.pi * P.T)), 0.75)


# ---- deciding, seeing, hearing, driving, chatting

def branching():
    """Marbles roll through the questions of a tree, and each ends with those of its own colour."""
    spots = {"top": (0, 2.7), "left": (-1.35, 1.6), "right": (1.35, 1.6)}
    ends = {(-2.1, 0.3): BLUE, (-0.65, 0.3): ORANGE, (0.65, 0.3): BLUE, (2.1, 0.3): ORANGE}
    ways = [("left", (-2.1, 0.3)), ("right", (2.1, 0.3)), ("left", (-0.65, 0.3)), ("right", (0.65, 0.3))]
    wire, turn, t = paint("wire", WIRE), min(3, int(P.T * 4)), P.T * 4 % 1
    for name in ("left", "right"):
        tube(wire, [(spots["top"][0], 0.15, spots["top"][1]), (spots[name][0], 0.15, spots[name][1])], 0.06)
        for end in ends:
            if (end[0] < 0) == (name == "left"):
                tube(wire, [(spots[name][0], 0.15, spots[name][1]), (end[0], 0.15, end[1] + 0.2)], 0.06)
    for name, (x, z) in spots.items():
        lit = bump((turn + (0.22 if name == "top" else 0.5)) / 4, 0.05) if name in ("top", ways[turn][0]) else 0
        shifted(lambda: P.block(mix(PURPLE, YELLOW, 0.7 * lit), "?", 0, width=1.1, size=0.85), x=x, y=0.2, z=z - 0.33, size=0.62 * (1 + 0.12 * lit))
    for k, (end, shade) in enumerate(ends.items()):
        cylinder(paint("dish", mix(shade, WHITE, 0.55)), 0.5, 0.14, (end[0], 0, end[1] - 0.2), bevel=0.05)
        for n, way in enumerate(ways[:turn]):
            if way[1] == end and P.T < 0.97:
                ball(paint("marble", shade, 0.15), 0.2, (end[0], -0.05, end[1] + 0.05))
    name, end = ways[turn]
    path = [(0, 3.55), spots["top"], spots[name], (end[0], end[1] + 0.05)]
    leg = min(2, int(t * 3))
    x, z = between(path[leg], path[leg + 1], smooth(t * 3 - leg))
    if P.T < 0.97:
        ball(paint("marble", ends[end], 0.15), 0.2, (x, -0.45 + 0.4 * (leg == 2) * smooth(t * 3 - 2), z))


def boxing():
    """A street with three things, and one after the other gets its box and its name."""
    box(paint("road", "#9fb3b6", 0.7), (7.0, 1.6, 0.1), (0, 0.2, -0.05), bevel=0.03)
    for k, (build, x, size, wide, tall, shade, name) in enumerate(((M.car, -1.95, 0.95, 2.5, 1.6, BLUE, "car"), (M.dog, 0.45, 0.72, 1.35, 1.65, ORANGE, "dog"), (M.child, 2.35, 0.95, 1.55, 2.05, GREEN, "child"))):
        shifted(build, x=x, size=size)
        g = part(0.08 + 0.22 * k, 0.2 + 0.22 * k) * (1 - part(0.92, 1))
        if g > 0.03:
            mat, grow = paint("frame", shade), 1.5 - 0.5 * g
            w, h, mid = wide * grow / 2, tall * grow / 2, tall / 2
            for a, b in (((-w, -h), (w, -h)), ((w, -h), (w, h)), ((w, h), (-w, h)), ((-w, h), (-w, -h))):
                tube(mat, [(x + a[0], -0.9, mid + a[1]), (x + b[0], -0.9, mid + b[1])], 0.05 * g)
            shifted(lambda: P.block(shade, name, 0, width=0.5 + 0.42 * len(name), size=0.75), x=x - wide / 2 + 0.42, y=-0.8, z=tall + 0.02, size=0.42 * g)


def borrowing():
    """Three trained layers move over to a new network. Only their old head stays behind, and a new one is put on."""
    off, go, on, end = part(0.08, 0.2), part(0.24, 0.48), part(0.54, 0.68), 1 - part(0.93, 1)
    for k, shade in enumerate((BLUE, TEAL, PURPLE)):
        t = part(0.24 + 0.05 * k, 0.44 + 0.05 * k) * end
        box(paint("ghost", PALE, 0.7), (1.9, 1.0, 0.42), (-1.8, 0.2, 0.3 + 0.52 * k), bevel=0.1)
        box(paint("layer", shade), (1.92, 1.02, 0.44), (-1.8 + 3.6 * t, 0.2 - 0.25 * math.sin(math.pi * t), 0.3 + 0.52 * k + 0.55 * math.sin(math.pi * t)), bevel=0.1)
    box(paint("old head", RED), (1.5, 0.95, 0.42), (-1.8, 0.2, 1.88 + 0.65 * off * end), bevel=0.1)
    if on * end > 0.02:
        box(paint("new head", GREEN), (1.5 * on, 0.95 * on, 0.42 * on), (1.8, 0.2, 1.88 + 1.2 * (1 - on * end)), bevel=0.1 * on)
    ok = part(0.72, 0.82) * end
    if ok > 0.02:
        shifted(M.check, x=1.8, y=-0.1, z=2.2, size=0.55 * ok)


def listening():
    """A girl speaks, the sound runs along, and letters come out of it."""
    shifted(M.girl, x=-2.6, z=0.2, size=0.95)
    for k in range(8):
        reach = part(0.05 + 0.03 * k, 0.12 + 0.03 * k) * (1 - part(0.93, 1))
        tall = reach * (0.1 + 0.62 * abs(math.sin(4 * math.pi * P.T - 0.8 * k)) * (0.5 + 0.5 * abs(math.sin(1.3 * k))))
        if reach > 0.02:
            tube(paint("wave", mix(TEAL, PURPLE, k / 7)), [(-1.6 + 0.23 * k, -0.1, 1.35 - tall), (-1.6 + 0.23 * k, -0.1, 1.35 + tall)], 0.075)
    for k, letter in enumerate("hello"):
        g = part(0.4 + 0.08 * k, 0.48 + 0.08 * k) * (1 - part(0.93, 1))
        if g > 0.03:
            shifted(lambda: P.block((BLUE, ORANGE, GREEN, PINK, PURPLE)[k], letter, 0, width=1.05, size=0.85), x=0.72 + 0.62 * k, z=1.0 + 0.5 * (1 - g), size=0.55 * g)


def translating():
    """Three words, and below them the same in another language, where two of them change places."""
    above, below = (("the", -2.0, BLUE), ("red", 0.0, RED), ("boat", 2.05, TEAL)), (("el", -2.0, BLUE), ("barco", 0.0, TEAL), ("rojo", 2.2, RED))
    end = 1 - part(0.93, 1)
    for k, (text, x, shade) in enumerate(above):
        shifted(lambda: P.block(shade, text, 0, width=0.7 + 0.42 * len(text), size=0.72), x=x, z=2.0, size=0.82 * (1 + 0.1 * bump(0.12 + 0.2 * k, 0.08)))
    for k, (text, x, shade) in enumerate(below):
        start = next(a[1] for a in above if a[2] == shade)
        g = part(0.14 + 0.22 * k, 0.3 + 0.22 * k) * end
        if g > 0.02:
            tube(paint("line", shade), [(start, 0.1, 1.95), between((start, 0.1, 1.95), (x, 0.1, 0.95), g)], 0.055)
        h = part(0.28 + 0.22 * k, 0.38 + 0.22 * k) * end
        if h > 0.03:
            shifted(lambda: P.block(shade, text, 0, width=0.7 + 0.42 * len(text), size=0.72), x=x, z=0.1, size=0.82 * h)


def driving():
    """A car sees something on the road, and steers around it."""
    box(paint("road", "#5b6b78", 0.8), (7.0, 2.9, 0.1), (0, 0.4, -0.05), bevel=0.03)
    for k in range(-1, 6):
        x = 3.3 - 1.5 * (k - (6 * P.T) % 1) - 0.6
        low, high = max(x - 0.4, -3.45), min(x + 0.4, 3.45)
        if high - low > 0.05:
            box(paint("dash", WHITE, 0.6), (high - low, 0.12, 0.03), ((low + high) / 2, 0.4, 0.02), bevel=0.01)
    away = part(0.28, 0.44) * (1 - part(0.76, 0.9))
    thing = -3.0 + 8.5 * (P.T - 0.04)
    if -2.9 < thing < 2.9:
        cone(paint("cone", ORANGE), 0.36, 0.06, 0.85, (thing, -0.35, 0.45), bevel=0.03)
        cylinder(paint("band", WHITE), 0.25, 0.16, (thing, -0.35, 0.42), bevel=0.02)
        box(paint("foot", NAVY), (0.8, 0.8, 0.08), (thing, -0.35, 0.04), bevel=0.02)
    if 0.05 < P.T < 0.42:
        shade = RED if P.T > 0.16 else YELLOW
        for side in (-0.3, 0, 0.3):
            tube(paint("beam", shade, 0.2), [(0.75, -0.35 + 1.5 * away, 0.55), (max(-2.9, thing + 0.35), -0.35 + side, 0.45 + 0.2 * abs(side))], 0.022)
    move(made_by(M.car), Matrix.Translation((1.7, -0.35 + 1.5 * away, 0.0)) @ Matrix.Rotation(0.28 * (bump(0.83, 0.1) - bump(0.36, 0.1)), 4, "Z") @ Matrix.Scale(0.8, 4))


def inventing():
    """A machine hands out a book. The glass looks closely, and there is no such book."""
    shifted(M.machine, x=-1.7, size=0.72)
    out, gone = part(0.12, 0.32), part(0.62, 0.72) * (1 - part(0.93, 1))
    if 0.12 < P.T < 0.72:
        shifted(M.book, x=-0.2 + 2.1 * out, y=-0.3, z=0.75 - 0.55 * out, size=(0.25 + 0.6 * out) * (1 - gone))
    if gone > 0.02:
        for k in range(8):
            a = k * math.pi / 4
            ball(paint("dust", WIRE), 0.11 * (1 - 0.6 * gone), (1.9 + 1.15 * gone * math.cos(a), -0.3, 1.1 + 1.0 * gone * math.sin(a)))
        shifted(M.question, x=1.9, y=-0.4, z=0.2, size=0.85 * gone)
    look = part(0.36, 0.46) * (1 - part(0.66, 0.74))
    if look > 0.02:
        magnifier((1.9 + 0.3 * math.sin(8 * math.pi * P.T), -1.3, 1.1 + 0.25 * math.cos(8 * math.pi * P.T)), 0.75 * look)


def choosing():
    """Two answers lie side by side. The better one gets the star."""
    pick, end = part(0.36, 0.56), 1 - part(0.93, 1)
    for x, rows, good in ((-1.55, (0.9, 0.6), False), (1.55, (1.0, 0.85, 1.0, 0.55), True)):
        chosen = part(0.56, 0.66) * end if good else 0
        box(paint("answer", mix(WHITE, GREEN, 0.45 * chosen), 0.5), (2.3, 0.3, 2.1), (x, 0.1, 1.2 + 0.12 * chosen), bevel=0.16)
        for k, wide in enumerate(rows):
            box(paint("line", TEAL if good else GREY, 0.5), (1.75 * wide, 0.08, 0.17), (x - 0.88 * (1 - wide), -0.1, 1.85 + 0.12 * chosen - 0.38 * k), bevel=0.04)
    x, z = between((0, 3.0), (2.4, 2.2), pick)
    if P.T < 0.95:
        shifted(lambda: P.star(paint("star", YELLOW, 0.25), (0, 0, 0), 0.55, 0.22), x=x, y=-0.4, z=z + 0.35 * math.sin(math.pi * pick), turn=360 * pick, size=(0.9 + 0.25 * bump(0.62, 0.06)) * min(1, P.T / 0.08) * end + 0.001)


FILMS = {   # the function and how many pictures
    "neuron": (neuron, 24), "forward": (net(False), 24), "backward": (net(True), 24), "relay": (relay, 36), "convolve": (convolve, 48),
    "leap": (leap, 36), "crawl": (crawl, 24), "fitting": (fitting, 24), "grouping": (grouping, 48), "aiming": (aiming, 36), "bending": (bending, 24), "spreading": (spreading, 24),
    "solving": (solving, 60), "lookahead": (lookahead, 36), "dice": (dice, 24), "toss": (toss, 24), "guessing": (guessing, 24), "sorting": (sorting, 36), "cutting": (cutting, 36),
    "searching": (searching, 30), "forging": (forging, 30), "unlocking": (unlocking, 24), "weighing": (weighing, 36), "weighing_up": (lambda: weighing(2, -1), 36), "shaking": (shaking, 30), "turning": (turning, 36),
    "measuring": (measuring, 30), "writing": (writing, 36), "clockwork": (clockwork, 24), "gears": (gears, 12), "machine": (M.machine, 24), "valley": (M.valley, 24),
    "batches": (batches, 60), "drifting": (drifting, 48), "mailing": (mailing, 72), "sliding": (sliding, 48), "matching": (comparing(M.girl, (0.85, 0.5, 0.7, 0.35), True), 40),
    "differing": (comparing(M.shopper, (0.3, 0.9, 0.65, 0.8), False), 40), "spoofing": (spoofing, 60),
    "denoising": (denoising, 48), "painting": (painting, 48), "soundwave": (soundwave, 24), "frames": (frames, 48), "checking": (checking, 48),
    "branching": (branching, 72), "boxing": (boxing, 48), "borrowing": (borrowing, 48), "listening": (listening, 48), "translating": (translating, 48), "driving": (driving, 48),
    "inventing": (inventing, 48), "choosing": (choosing, 48),
}
# The props that the scenes use too. They are made again here, larger than for the lists of the app.
AGAIN = ("attention", "squeeze", "maze", "river", "chess", "nextword", "agent", "flowers", "bell", "fire", "trophy", "rocket")
FRONT = ("convolve", "grouping", "turning", "weighing", "weighing_up", "bending", "fitting", "clockwork", "gears", "toss", "aiming", "unlocking", "batches", "drifting", "mailing", "sliding", "matching", "differing", "spoofing", "denoising", "painting", "soundwave", "frames", "checking", "branching", "boxing", "borrowing", "listening", "translating", "inventing", "choosing")   # seen from the front


def shoot(name):
    """One picture of a film at the moment P.T."""
    if name in FILMS:
        scene, front = P.new_scene(), name in FRONT
        FILMS[name][0]()
        P.light_and_camera(scene, target=(0, 0, 1.45), distance=12.0, height=2.6 if front else 3.4, side=-0.9 if front else -2.4, lens=58)
        P.render(scene, name)
    else:
        P.MAKERS[name]()


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    P.MOVING, P.OUT, usual = True, os.path.abspath(args[0]), P.new_scene

    def large(size=None):
        scene = usual(size)
        scene.render.resolution_x = scene.render.resolution_y = 560
        scene.cycles.samples = 16
        return scene
    peek = "--peek" in args        # only five moments, for a first look
    if not peek:
        P.new_scene = large
    for name in [a for a in args[1:] if a != "--peek"] or [*FILMS, *AGAIN]:
        P.FRAMES = frames = 5 if peek else FILMS[name][1] if name in FILMS else 24
        for k in range(frames):
            P.T = k / frames + (0.06 if peek else 0)
            shoot(name)
        print("DONE", name, flush=True)
