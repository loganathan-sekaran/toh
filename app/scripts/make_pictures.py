"""Lesson pictures for Easy Learn AI, made headless with Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P make_pictures.py -- OUT_DIR [name ...]

    ... -- OUT_DIR --moving [name ...]

Writes one transparent PNG per picture into OUT_DIR. With no names, makes all of them.
With --moving it writes FRAMES small pictures of each prop, NAME-00.png and on, that make a
loop. trim_pictures.py turns both into the files of the app.
Everything is built from simple shapes by this script, so there is nothing else to load.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Matrix  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MOVING = "--moving" in args
SHAPES = "--shapes" in args  # write the 3D shape of each model, as a .glb file, and no picture
args = [a for a in args if a not in ("--moving", "--shapes")]
FRAMES = 24
T = None        # the moment in the loop, from 0 to 1, or None for a still picture


def swing(turns=1, shift=0.0):
    """From -1 to 1 and back, `turns` times in a loop. 0 in a still picture."""
    return 0.0 if T is None else math.sin(2 * math.pi * (turns * T + shift))


def hop(shift=0.0, long=0.3):
    """A single hop in the loop: 0 on the ground, 1 at the top."""
    if T is None:
        return 0.0
    t = (T - shift) % 1
    return math.sin(math.pi * t / long) if t < long else 0.0


def there(still=1.0, rest=0.12):
    """Goes smoothly from 0 to 1 and back, with a short rest at both ends."""
    if T is None:
        return still
    t = T * 2 if T < 0.5 else 2 - T * 2
    t = min(1, max(0, (t - rest) / (1 - 2 * rest)))
    return t * t * (3 - 2 * t)


def move(objects, matrix):
    bpy.context.view_layer.update()
    for obj in objects:
        obj.matrix_world = matrix @ obj.matrix_world


def made_by(build):
    """Runs `build` and returns the objects it made."""
    before = set(bpy.data.objects)
    build()
    return [o for o in bpy.data.objects if o not in before]


def turned(at, degrees, axis):
    return Matrix.Translation(at) @ Matrix.Rotation(math.radians(degrees), 4, axis) @ Matrix.Translation([-v for v in at])


OUT = os.path.abspath(args[0]) if args else os.path.abspath("out")
WANTED = args[1:]
os.makedirs(OUT, exist_ok=True)


def colour(hex_code):
    r, g, b = (int(hex_code[i:i + 2], 16) / 255 for i in (1, 3, 5))
    to_linear = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (to_linear(r), to_linear(g), to_linear(b), 1)


def material(name, hex_code, rough=0.55):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = colour(hex_code)
    shader.inputs["Roughness"].default_value = rough
    return m


def finish(obj, mat, bevel=0.0, smooth=True):
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("soft edges", "BEVEL")
        mod.width, mod.segments = bevel, 4
    if smooth:
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
    return obj


def box(mat, size, at, bevel=0.04):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    obj = bpy.context.object
    obj.scale = size
    return finish(obj, mat, bevel, smooth=False)


def cylinder(mat, radius, depth, at, bevel=0.03, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=at, vertices=64, rotation=rotation)
    return finish(bpy.context.object, mat, bevel)


def ball(mat, radius, at, squash=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=at, segments=48, ring_count=24)
    obj = bpy.context.object
    obj.scale = squash
    return finish(obj, mat)


def new_scene(size=None):
    size = 260 if MOVING else size or 640
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 14 if MOVING else 64
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("soft light")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.95, 1.0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.55
    scene.world = world
    return scene


def light_and_camera(scene, target=(0, 0, 0.6), distance=9.0, height=4.2, lens=60, side=-5.5):
    bpy.ops.object.empty_add(location=target)
    aim = bpy.context.object
    bpy.ops.object.camera_add(location=(side, -distance, height))
    camera = bpy.context.object
    camera.data.lens = lens
    track = camera.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = camera
    for at, power, size in (((-4, -5, 7), 900, 6), ((6, -2, 4), 300, 5), ((0, 6, 5), 250, 6)):
        bpy.ops.object.light_add(type="AREA", location=at)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size = power, size
        aim_at = lamp.constraints.new("TRACK_TO")
        aim_at.target, aim_at.track_axis, aim_at.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"


def save_shape(name):
    """Writes what stands in the scene as NAME.glb, with its colours, for use in other programs."""
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, name + ".glb"), export_format="GLB", export_apply=True, export_cameras=False, export_lights=False, export_yup=True)
    print("WROTE", os.path.join(OUT, name + ".glb"), flush=True)


def render(scene, name):
    scene.render.filepath = os.path.join(OUT, f"{name}-{round(T * FRAMES):02d}.png" if MOVING else name + ".png")
    bpy.ops.render.render(write_still=True)
    if not MOVING:
        print("WROTE", scene.render.filepath)


DISCS = ["#f2c230", "#ef8a2b", "#e2513b", "#d13f7c", "#8f56c4"]


def hanoi():
    scene = new_scene()
    wood = material("wood", "#e9c79a", 0.7)
    box(wood, (5.6, 1.9, 0.28), (0, 0, 0.14), bevel=0.08)
    for x in (-1.8, 0, 1.8):
        cylinder(wood, 0.09, 2.5, (x, 0, 1.5), bevel=0.04)
    # four discs on the first peg, one on its way to the last
    for i, radius in enumerate((0.8, 0.66, 0.52, 0.38)):
        cylinder(material("disc", DISCS[3 - i], 0.4), radius, 0.3, (-1.8, 0, 0.45 + 0.32 * i), bevel=0.1)
    g = there()     # the smallest disc: up from the tower, across, and down on the last peg
    x = -1.8 + 3.6 * min(1, max(0, (g - 0.3) / 0.4))
    z = 1.73 + (3.15 - 1.73) * min(1, g / 0.3) if g < 0.3 else 3.15 if g < 0.7 else 3.15 - 2.7 * (g - 0.7) / 0.3
    cylinder(material("disc", DISCS[4], 0.4), 0.3, 0.3, (x, 0, z), bevel=0.1)
    light_and_camera(scene, target=(0, 0, 1.15), distance=10.5, height=4.6, side=-3.5)
    render(scene, "hanoi")


def river():
    scene = new_scene()
    bank = material("bank", "#7fb069", 0.9)
    water = material("water", "#2f8fbd", 0.15)
    box(bank, (2.0, 3.4, 0.5), (-2.3, 0, 0.25), bevel=0.12)
    box(bank, (2.0, 3.4, 0.5), (2.3, 0, 0.25), bevel=0.12)
    box(water, (2.6, 3.4, 0.3), (0, 0, 0.15), bevel=0.02)
    # the boat, mid-river, with the farmer and the goat aboard
    sail = (there(0.5) - 0.5) * 1.15
    boat = material("boat", "#b5733c", 0.6)
    box(boat, (1.3, 0.62, 0.2), (sail, -0.2, 0.42 + 0.03 * swing(3)), bevel=0.09)
    def figure(mat, at, tall, wide):
        ball(mat, wide, (at[0], at[1], at[2] + tall * 0.42), squash=(1, 1, tall / (2 * wide) * 0.8))
        ball(mat, wide * 0.62, (at[0], at[1], at[2] + tall * 0.92))
    figure(material("farmer", "#f2c230", 0.5), (sail - 0.28, -0.2, 0.5 + 0.03 * swing(3)), 0.95, 0.24)
    figure(material("goat", "#f4d9b8", 0.6), (sail + 0.32, -0.2, 0.5 + 0.03 * swing(3) + 0.08 * hop(0.2, 0.15)), 0.6, 0.2)
    wolf = material("wolf", "#8a7fb5", 0.6)
    figure(wolf, (-2.4, -0.4, 0.5), 0.7, 0.24)
    for dx in (-0.12, 0.12):  # ears
        bpy.ops.mesh.primitive_cone_add(radius1=0.07, depth=0.16, location=(-2.4 + dx, -0.4, 1.32))
        finish(bpy.context.object, wolf)
    cabbage = material("cabbage", "#58b368", 0.7)
    ball(cabbage, 0.3, (-2.2, 0.7, 0.78), squash=(1, 1, 0.85))
    ball(material("cabbage light", "#8fd08a", 0.7), 0.2, (-2.2, 0.7, 0.95), squash=(1, 1, 0.8))
    light_and_camera(scene, target=(0, 0, 0.55), distance=10.5, height=6.0, side=-3.0)
    render(scene, "river")


SEVEN = ["00000000", "01111110", "00000110", "00001100", "00011000", "00110000", "00110000", "00000000"]


def digits():
    scene = new_scene()
    paper = material("paper", "#ffffff", 0.8)
    ink = material("ink", "#12282c", 0.45)
    grey = material("faint", "#c9d6d8", 0.8)
    box(paper, (4.5, 4.5, 0.2), (0, 0, 0.1), bevel=0.1)
    for row, line in enumerate(SEVEN):
        for col, value in enumerate(line):
            x, y = (col - 3.5) * 0.5, (3.5 - row) * 0.5
            if value == "1":
                box(ink, (0.44, 0.44, 0.5), (x, y, 0.45), bevel=0.05)
            else:
                box(grey, (0.44, 0.44, 0.06), (x, y, 0.23), bevel=0.02)
    # one 3x3 filter hovering over the stroke
    frame = material("filter", "#ef8a2b", 0.4)
    fx, fy = (0.75, 1.0) if T is None else (1.2 * math.cos(2 * math.pi * T), 1.0 * math.sin(2 * math.pi * T))
    for dx, dy, sx, sy in ((0, 0.75, 1.6, 0.1), (0, -0.75, 1.6, 0.1), (0.75, 0, 0.1, 1.6), (-0.75, 0, 0.1, 1.6)):
        box(frame, (sx, sy, 0.1), (fx + dx, fy + dy, 1.15), bevel=0.03)
    light_and_camera(scene, target=(0, 0, 0.4), distance=9.5, height=7.5, side=-3.5)
    render(scene, "digits")


def tutor(scene):
    """The mascot: a small friendly robot."""
    body = material("body", "#7fd6cf", 0.4)
    dark = material("dark", "#12282c", 0.3)
    warm = material("warm", "#f2c230", 0.4)
    box(body, (1.9, 1.5, 1.5), (0, 0, 1.45), bevel=0.4)                       # head
    box(material("face", "#eaf3f3", 0.35), (1.45, 0.1, 0.95), (0, -0.76, 1.45), bevel=0.2)
    for x in (-0.36, 0.36):
        ball(dark, 0.15, (x, -0.84, 1.55), squash=(1, 0.5, 1.15))          # eyes
    box(dark, (0.42, 0.05, 0.07), (0, -0.84, 1.17), bevel=0.03)              # smile
    box(body, (1.25, 1.0, 0.55), (0, 0, 0.36), bevel=0.2)                    # shoulders
    cylinder(body, 0.05, 0.5, (0, 0, 2.42), bevel=0)                         # antenna
    ball(warm, 0.17, (0, 0, 2.75))
    for x in (-1.06, 1.06):
        cylinder(warm, 0.2, 0.18, (x, 0, 1.45), bevel=0.05, rotation=(0, math.pi / 2, 0))  # ears


def basics():
    scene = new_scene()
    tutor(scene)
    light_and_camera(scene, target=(0, 0, 1.45), distance=8.5, height=2.6, side=-2.6)
    render(scene, "basics")


def icon():
    scene = new_scene(size=1024)
    scene.render.film_transparent = False
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = colour("#0e5a5e")
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    tutor(scene)
    light_and_camera(scene, target=(0, 0, 1.5), distance=8.5, height=2.2, side=0.0, lens=62)
    render(scene, "icon")


def tube(mat, points, thickness=0.04):
    """A round tube through the given points."""
    data = bpy.data.curves.new("tube", "CURVE")
    data.dimensions = "3D"
    data.bevel_depth, data.bevel_resolution, data.use_fill_caps = thickness, 6, True
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, at in zip(spline.points, points):
        point.co = (*at, 1)
    obj = bpy.data.objects.new("tube", data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def words(mat, text, at, size=0.6, rotation=(math.pi / 2, 0, 0)):
    """Raised lettering, facing the viewer unless turned."""
    bpy.ops.object.text_add(location=at, rotation=rotation)
    obj = bpy.context.object
    obj.data.body, obj.data.size, obj.data.extrude = text, size, 0.03
    obj.data.align_x, obj.data.align_y = "CENTER", "CENTER"
    obj.data.materials.append(mat)
    return obj


def block(shade, text, x, z=0.6, width=1.1, y=0, ink="#ffffff", size=0.7):
    """A toy block with a word or letter on its front."""
    box(material("block", shade, 0.4), (width, 1.1, 1.1), (x, y, z), bevel=0.12)
    if text:
        words(material("ink", ink, 0.5), text, (x, y - 0.57, z), size)


BLUE, ORANGE, PURPLE, TEAL, PINK, YELLOW, WHITE, GREY = "#2f7de1", "#ef8a2b", "#8f56c4", "#35c7bd", "#e0518d", "#f2c230", "#f4fbfb", "#9fb3b6"


def networks():
    scene = new_scene()
    wire = material("wire", WHITE, 0.5)
    layers = [(-1.9, 3, ORANGE), (0, 4, TEAL), (1.9, 2, YELLOW)]
    spots = [[(x, (k - (n - 1) / 2) * 0.95 + 1.8) for k in range(n)] for x, n, _ in layers]
    for left, right in zip(spots, spots[1:]):
        for a in left:
            for b in right:
                tube(wire, [(a[0], 0, a[1]), (b[0], 0, b[1])], 0.025)
    for (x, n, shade), column in zip(layers, spots):
        for at in column:
            ball(material("node", shade, 0.3), 0.36 * (1 + 0.32 * hop(0.12 + 0.25 * (x + 1.9) / 1.9, 0.3)), (at[0], 0, at[1]))
    light_and_camera(scene, target=(0, 0, 1.8), distance=9.5, height=2.8, side=-2.2)
    render(scene, "networks")


def house(at, scale, wall, roof):
    x, y, z = at
    box(material("wall", wall, 0.6), (scale, scale, scale * 0.85), (x, y, z + scale * 0.425), bevel=0.03)
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=scale * 0.86, depth=scale * 0.6, location=(x, y, z + scale * 1.13), rotation=(0, 0, math.pi / 4))
    finish(bpy.context.object, material("roof", roof, 0.5), smooth=False)
    box(material("door", "#12282c", 0.6), (scale * 0.24, 0.04, scale * 0.42), (x, y - scale * 0.51, z + scale * 0.21), bevel=0.01)


def line():
    scene = new_scene()
    off = 1 - there()
    tube(material("line", YELLOW, 0.3), [(-2.8, 0.9, 0.6 + 1.5 * off), (2.8, 0.9, 3.4 - 1.7 * off)], 0.07)
    for x, size in ((-2.1, 0.7), (-0.75, 0.95), (0.85, 1.25), (2.45, 1.6)):
        house((x, 0, 0.16 * hop(0.45 + 0.05 * x / 0.9, 0.16)), size, "#f4e3c8", ORANGE)
    light_and_camera(scene, target=(0.1, 0, 1.4), distance=10.5, height=3.6, side=-3.0)
    render(scene, "line")


def boundary():
    scene = new_scene()
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(material("tile", "#bcd6f7" if sx * sy > 0 else "#fbd9b4", 0.7), (2.1, 2.1, 0.2), (sx * 1.07, sy * 1.07, 0.1), bevel=0.05)
            for dx, dy in ((-0.45, 0.3), (0.4, 0.45), (0.1, -0.4)):
                ball(material("dot", BLUE if sx * sy > 0 else ORANGE, 0.3), 0.27, (sx * 1.07 + dx, sy * 1.07 + dy, 0.46 + 0.5 * hop((0.05 if sx * sy > 0 else 0.55) + 0.05 * dx, 0.32)))
    light_and_camera(scene, target=(0, 0, 0.3), distance=8.5, height=7.0, side=-3.0)
    render(scene, "boundary")


def flowers():
    scene = new_scene()
    stem, middle = material("stem", "#4c9a5b", 0.6), material("middle", YELLOW, 0.5)
    for x, tall, shade in ((-1.5, 1.7, BLUE), (0, 2.4, ORANGE), (1.5, 1.9, PURPLE)):
        def grow():
            tube(stem, [(x, 0, 0), (x, 0, tall)], 0.06)
            ball(stem, 0.3, (x + 0.26, 0, tall * 0.4), squash=(1, 0.3, 0.4))
            petal = material("petal", shade, 0.45)
            for k in range(6):
                a = k * math.pi / 3
                ball(petal, 0.36, (x + 0.42 * math.cos(a), -0.02, tall + 0.42 * math.sin(a)), squash=(1, 0.35, 1))
            ball(middle, 0.26, (x, -0.16, tall), squash=(1, 0.6, 1))
        move(made_by(grow), turned((x, 0, 0), 9 * swing(1, 0.12 * x), "Y"))
    light_and_camera(scene, target=(0, 0, 1.55), distance=9.0, height=2.6, side=-2.0)
    render(scene, "flowers")


def clusters():
    scene = new_scene()
    box(material("plate", WHITE, 0.7), (4.6, 4.2, 0.18), (0, 0, 0.09), bevel=0.1)
    for (x, y), shade in (((-1.2, 0.8), BLUE), ((1.3, 0.9), ORANGE), ((0.1, -1.1), PURPLE)):
        m = material("dot", shade, 0.3)
        for k in range(7):
            a, d = k * 2.4 + 0.5 * swing(), (0.22 + 0.09 * k) * (1 + 0.55 * (1 - there()))
            ball(m, 0.21, (x + d * math.cos(a), y + d * math.sin(a), 0.4))
        tube(material("pole", "#12282c", 0.5), [(x, y, 0.2), (x, y, 1.7)], 0.04)
        box(m, (0.6, 0.05, 0.38), (x + 0.32, y, 1.5 + 0.05 * swing(2, 0.2 * x)), bevel=0.02)
    light_and_camera(scene, target=(0, 0, 0.5), distance=8.5, height=6.0, side=-3.0)
    render(scene, "clusters")


def squeeze():
    scene = new_scene()
    glass = material("funnel", TEAL, 0.3)
    for x, turn in ((-0.95, math.pi / 2), (0.95, -math.pi / 2)):
        bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=1.15, radius2=0.2, depth=1.5, location=(x, 0, 1.4), rotation=(0, turn, 0))
        finish(bpy.context.object, glass, 0.04)
    along = (there(0.5) - 0.5) * 3.0
    ball(material("code", YELLOW, 0.3), 0.34 + 0.12 * abs(along), (along, -0.0 if abs(along) < 0.2 else -0.9 * min(1, abs(along) / 0.9), 1.4))
    for side in (-1, 1):
        for i in range(3):
            for j in range(3):
                on = (i, j) in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 1))
                box(material("pixel", "#12282c" if on else WHITE, 0.6), (0.12, 0.52, 0.52), (side * 2.3, (1 - j) * 0.55 * -1, 1.4 + (1 - i) * 0.55), bevel=0.03)
    light_and_camera(scene, target=(0, 0, 1.4), distance=8.5, height=3.4, side=-4.5)
    render(scene, "squeeze")


def letters():
    scene = new_scene()
    for x, text, shade in ((-1.85, "c", BLUE), (-0.62, "a", ORANGE), (0.62, "t", PURPLE), (1.85, "?", GREY)):
        last = text == "?"
        up = 0.7 * hop(0.05 + 0.11 * (x + 1.85) / 1.23, 0.24) + (0.5 * hop(0.6, 0.35) if last else 0)
        def one():
            block(shade, text, x, size=0.95)
            if last and T is not None:      # it spins, so it is marked on every side
                for q in (1, 2, 3):
                    move(made_by(lambda: words(material("ink", "#ffffff", 0.5), text, (x, -0.57, 0.6), 0.95)), turned((x, 0, 0.6), 90 * q, "Z"))
        parts = made_by(one)
        move(parts, Matrix.Translation((0, 0, up)) @ turned((x, 0, 0.6), 360 * min(1, max(0, (T - 0.6) / 0.35)) if last and T is not None else 0, "Z"))
    light_and_camera(scene, target=(0, 0, 0.75 if MOVING else 0.6), distance=9.0, height=3.0, side=-2.6)
    render(scene, "letters")


def meanings():
    scene = new_scene()
    box(material("floor", "#d7e6e7", 0.8), (4.8, 4.2, 0.12), (0, 0, 0.0), bevel=0.05)
    for x, y, text, shade in ((-1.4, 0.8, "cat", ORANGE), (-0.5, -0.6, "dog", ORANGE), (1.5, 1.0, "car", BLUE), (1.35, -0.95, "bus", BLUE)):
        if T is not None:   # words of a kind drift together, and apart again
            near, (cx, cy) = there(), (-0.95, 0.1) if shade == ORANGE else (1.42, 0.02)
            x, y = cx + (x - cx) * (1.35 - 0.5 * near), cy + (y - cy) * (1.25 - 0.45 * near)
        tube(material("pin", "#12282c", 0.5), [(x, y, 0), (x, y, 0.75)], 0.035)
        box(material("sign", shade, 0.4), (1.2, 0.18, 0.62), (x, y, 1.02), bevel=0.06)
        words(material("ink", "#ffffff", 0.5), text, (x, y - 0.12, 1.0), 0.5)
    light_and_camera(scene, target=(0, 0, 0.6), distance=10.0, height=5.2, side=-2.0)
    render(scene, "meanings")


def mood():
    scene = new_scene()
    dark = material("dark", "#12282c", 0.3)
    for x, shade, bend in ((-1.15, YELLOW, 1), (1.15, "#6fa8dc", -1)):
        before = set(bpy.data.objects)
        ball(material("face", shade, 0.3), 1.0, (x, 0, 1.1))
        for dx in (-0.32, 0.32):
            ball(dark, 0.12, (x + dx, -0.92, 1.35), squash=(1, 0.5, 1.3 if T is None or not 0.8 < T < 0.88 else 0.15))
        tube(dark, [(x + 0.42 * math.sin(a), -0.99, 0.88 - bend * 0.16 * math.cos(a) + bend * 0.05) for a in (i * math.pi / 14 - math.pi / 2.4 for i in range(12))], 0.05)
        # the happy one bounces, the sad one sways slowly
        move([o for o in bpy.data.objects if o not in before], Matrix.Translation((0, 0, 0.35 * abs(swing()) if bend == 1 else 0)) @ turned((x, 0, 0.1), 5 * swing(2) if bend == 1 else 9 * swing(), "Y"))
    light_and_camera(scene, target=(0, 0, 1.1), distance=8.5, height=2.0, side=-1.0)
    render(scene, "mood")


def attention():
    scene = new_scene()
    shades = (GREY, ORANGE, GREY, GREY, TEAL)
    for i, shade in enumerate(shades):
        here = T is not None and i < 4
        lit = here and int(T * 4) == i
        block(ORANGE if lit else GREY if here else shade, "", -2.4 + 1.2 * i, z=0.6 + (0.16 * math.sin(math.pi * (T * 4 % 1)) if lit else 0), width=1.0)
    look = 1 if T is None else int(T * 4)      # it looks at one block after another
    for i in range(4):
        thick = (0.12 if i == look else 0.03) if MOVING else (0.03, 0.12, 0.05, 0.03)[i]
        a, b = -2.4 + 1.2 * i, 2.4
        tube(material("arc", YELLOW, 0.3), [((a + b) / 2 - (b - a) / 2 * math.cos(t), 0, 1.15 + (0.5 + 0.35 * (b - a)) * math.sin(t)) for t in (k * math.pi / 24 for k in range(25))], thick)
    light_and_camera(scene, target=(0, 0, 1.4), distance=10.0, height=3.2, side=-2.4)
    render(scene, "attention")


MAZE = ["#######", "#S....#", "###.#.#", "#...#.#", "#.###.#", "#....G#", "#######"]


WAY = [(1, 1), (1, 5), (5, 5)]       # the corners of the way from start to goal, as row and column


def along_maze(t):
    legs = [math.dist(a, b) for a, b in zip(WAY, WAY[1:])]
    far = t * sum(legs)
    for (a, b), leg in zip(zip(WAY, WAY[1:]), legs):
        if far <= leg:
            i, j = (p + (q - p) * far / leg for p, q in zip(a, b))
            return (j - 3) * 0.62, (3 - i) * 0.62
        far -= leg
    return (WAY[-1][1] - 3) * 0.62, (3 - WAY[-1][0]) * 0.62


def maze():
    scene = new_scene()
    wall = material("wall", TEAL, 0.5)
    box(material("floor", WHITE, 0.8), (4.5, 4.5, 0.12), (0, 0, 0), bevel=0.03)
    for i, row in enumerate(MAZE):
        for j, what in enumerate(row):
            x, y = (j - 3) * 0.62, (3 - i) * 0.62
            if what == "#":
                box(wall, (0.62, 0.62, 0.55), (x, y, 0.3), bevel=0.04)
            elif what == "S":
                bx, by = (x, y) if T is None else along_maze(there())
                ball(material("ball", ORANGE, 0.3), 0.24, (bx, by, 0.32))
            elif what == "G":
                tube(material("pole", "#12282c", 0.5), [(x, y, 0), (x, y, 1.3)], 0.035)
                box(material("flag", YELLOW, 0.4), (0.5, 0.05, 0.34), (x + 0.26, y, 1.12), bevel=0.02)
    light_and_camera(scene, target=(0, 0, 0.3), distance=7.5, height=8.0, side=-2.6)
    render(scene, "maze")


def magnifier(at, size=1.0, tilt=0.5):
    """A magnifying glass facing the viewer, its handle down to the right."""
    x, y, z = at
    ring = [(x + size * 0.7 * math.cos(a), y, z + size * 0.7 * math.sin(a)) for a in (k * math.pi / 24 for k in range(49))]
    tube(material("rim", "#12282c", 0.3), ring, 0.09 * size)
    tube(material("handle", "#b5733c", 0.5), [(x + size * 0.55, y, z - size * 0.55), (x + size * 1.25, y, z - size * 1.25)], 0.13 * size)


def gan():
    scene = new_scene()
    for x, shade, mark in ((-1.35, YELLOW, "1"), (0.95, "#d9b24a", "1")):
        cylinder(material("coin", shade, 0.25), 1.0, 0.22, (x, 0, 1.15), rotation=(math.pi / 2, 0, 0), bevel=0.05)
        cylinder(material("coin inside", shade, 0.35), 0.78, 0.26, (x, 0, 1.15), rotation=(math.pi / 2, 0, 0), bevel=0.03)
        words(material("mark", "#7a5410", 0.5), mark if x < 0 else "7", (x, -0.16, 1.15), 1.1)
    magnifier((1.0 - 2.35 * (1 - there()), -0.9, 1.2 + 0.1 * swing(2)), 1.25)
    light_and_camera(scene, target=(0.25, 0, 0.95), distance=10.5, height=2.9, side=-1.8)
    render(scene, "gan")


def tokens():
    scene = new_scene()
    x = -2.55
    for text, width, shade in (("un", 1.25, BLUE), ("break", 2.15, ORANGE), ("able", 1.7, PURPLE)):
        gap = 0 if T is None else (1 - there()) * 0.42 - 0.13 * there()
        block(shade, text, x + width / 2 + gap * {"un": -1, "break": 0, "able": 1}[text], width=width, size=0.66)
        x += width + 0.14
    light_and_camera(scene, target=(0.05, 0, 0.6), distance=10.2 if MOVING else 9.0, height=3.2, side=-2.4)
    render(scene, "tokens")


def nextword():
    scene = new_scene()
    glass, hot = material("glass", WHITE, 0.2), material("hot", "#e2513b", 0.3)
    tube(glass, [(-1.5, 0, 0.7), (-1.5, 0, 3.1)], 0.3)
    ball(hot, 0.55, (-1.5, -0.05, 0.6))
    tube(hot, [(-1.5, -0.24, 0.6), (-1.5, -0.24, 2.2 if T is None else 1.2 + 1.7 * there())], 0.12)
    for y, z, turn, shade in ((0.1, 0.65, 0.35, TEAL), (0.0, 1.95, -0.25, YELLOW)):
        before = set(bpy.data.objects)
        bpy.ops.mesh.primitive_cube_add(size=1.15, location=(0.9, y, z), rotation=(0, 0, turn))
        finish(bpy.context.object, material("die", shade, 0.35), 0.14, smooth=False)
        for q in range(4):     # marked on every side, because they spin
            def pips():
                for a, b in ((-0.28, -0.28), (0.28, 0.28), (0, 0)) if shade == TEAL else ((-0.28, -0.28), (0.28, 0.28), (-0.28, 0.28), (0.28, -0.28)):
                    ball(material("pip", "#12282c", 0.4), 0.1, (0.9 + a * math.cos(turn) + 0.58 * math.sin(turn), y + a * math.sin(turn) - 0.58 * math.cos(turn), z + b), squash=(1, 0.5, 1))
            move(made_by(pips), turned((0.9, y, z), 90 * q, "Z"))
        jump = hop(0.1 if shade == YELLOW else 0.5, 0.38)
        spin = 0 if T is None else 360 * min(1, max(0, (T - (0.1 if shade == YELLOW else 0.5)) / 0.38))
        lifted = 0.9 * jump + (0.55 * hop(0.5, 0.38) if shade == YELLOW else 0)
        move([o for o in bpy.data.objects if o not in before], Matrix.Translation((0, 0, lifted if shade == YELLOW else 0.25 * jump)) @ turned((0.9, y, z), spin, "Z"))
    light_and_camera(scene, target=(-0.1, 0, 1.55), distance=8.5, height=3.0, side=-2.2)
    render(scene, "nextword")


def rag():
    scene = new_scene()
    page = material("page", "#fffaf0", 0.7)
    for k, (shade, turn) in enumerate(((BLUE, 0.06), (ORANGE, -0.08), (PURPLE, 0.1))):
        z = 0.25 + 0.5 * k
        for part, size, up in ((material("cover", shade, 0.45), (2.9, 2.0, 0.07), 0.2), (material("cover", shade, 0.45), (2.9, 2.0, 0.07), -0.2), (page, (2.75, 1.85, 0.34), 0)):
            box(part, size, (-0.4, 0, z + up), bevel=0.02).rotation_euler = (0, 0, turn)
        spine = box(material("cover", shade, 0.45), (0.08, 2.0, 0.46), (-0.4 - 1.42 * math.cos(turn), -1.42 * math.sin(turn), z), bevel=0.02)
        spine.rotation_euler = (0, 0, turn)
    magnifier((0.9 - 0.9 * (1 - there()), -1.4, 1.75 - 0.95 * (1 - there())), 1.0)
    light_and_camera(scene, target=(0, 0, 1.0), distance=9.0, height=3.8, side=-3.0)
    render(scene, "rag")


def agent():
    from make_professor import Group, arm, head, shoulders
    scene = new_scene()
    with Group() as top:
        head(1.0 if T is not None and 0.86 < T < 0.94 else 0.0, gaze=(0.05 * (1 if T is None else math.copysign(1, T - 0.5)), -0.03))
    top.move(turned((0, 0, 1), 5 * (1 if T is None else 2 * there() - 1), "Y"))
    shoulders()
    pick = 1.0 if T is None else there()          # his hand goes from one tool to the other
    arm(-1, (-1.35, -0.75, 0.45 + 0.4 * (1 - pick)), elbow=(-1.05, -0.3, 0.2))
    arm(1, (1.35, -0.75, 0.45 + 0.4 * pick), elbow=(1.05, -0.3, 0.2))
    cx, lx = -1.95, 1.95
    box(material("calculator", "#3b4a63", 0.4), (0.85, 0.16, 1.15), (cx, -0.7, 0.75), bevel=0.06)
    box(material("screen", "#bfe8c9", 0.4), (0.65, 0.05, 0.26), (cx, -0.8, 1.1), bevel=0.02)
    for i in range(3):
        for j in range(3):
            pressed = T is not None and T < 0.45 and int(T * 20) == (i * 3 + j) % 9
            box(material("key", YELLOW if pressed else ORANGE if j == 2 else WHITE, 0.5), (0.16, 0.05, 0.14), (cx - 0.22 + 0.22 * j, -0.77 if pressed else -0.8, 0.8 - 0.2 * i), bevel=0.02)
    box(material("list", WHITE, 0.7), (0.95, 0.08, 1.25), (lx, -0.7, 0.8), bevel=0.03)
    for i in range(3):
        ticked = T is None or T > 0.5 + 0.13 * i
        box(material("tick", "#1f8a5b" if ticked else "#d5dfe0", 0.5), (0.17, 0.05, 0.17), (lx - 0.3, -0.76, 1.15 - 0.33 * i), bevel=0.02)
        box(material("row", GREY, 0.6), (0.5, 0.05, 0.08), (lx + 0.11, -0.76, 1.15 - 0.33 * i), bevel=0.01)
    light_and_camera(scene, target=(0, 0, 1.4), distance=9.5, height=2.4, side=-1.2)
    render(scene, "agent")


def lathe(mat, at, rings):
    """A turned piece: cones on top of each other. `rings`: (lower radius, upper radius, height)."""
    x, y, z = at
    for r1, r2, tall in rings:
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=r1, radius2=r2, depth=tall, location=(x, y, z + tall / 2))
        finish(bpy.context.object, mat, 0.03)
        z += tall
    return z


def chess():
    """The queen comes over, and the king falls."""
    scene = new_scene()
    light, dark = material("light square", "#fff4dc", 0.5), material("dark square", TEAL, 0.5)
    box(material("rim", "#24356b", 0.4), (4.5, 4.5, 0.2), (0, 0, -0.03), bevel=0.06)
    for i in range(4):
        for j in range(4):
            box(light if (i + j) % 2 else dark, (1.0, 1.0, 0.16), (j - 1.5, i - 1.5, 0.06), bevel=0.02)
    gold, navy = material("queen", YELLOW, 0.2), material("king", "#24356b", 0.25)
    k = there()

    def queen():
        top = lathe(gold, (-1.5, -1.5, 0.14), ((0.42, 0.36, 0.16), (0.3, 0.16, 0.75), (0.26, 0.26, 0.08), (0.17, 0.32, 0.32)))
        for a in range(6):
            ball(gold, 0.085, (-1.5 + 0.28 * math.cos(a * math.pi / 3), -1.5 + 0.28 * math.sin(a * math.pi / 3), top + 0.03))
        ball(material("jewel", "#ff5f8f", 0.2), 0.13, (-1.5, -1.5, top + 0.06))
    move(made_by(queen), Matrix.Translation((2 * k, 2 * k, 0.25 * math.sin(math.pi * k))))

    def king():
        top = lathe(navy, (1.5, 1.5, 0.14), ((0.44, 0.38, 0.16), (0.32, 0.18, 0.9), (0.28, 0.28, 0.08), (0.2, 0.3, 0.3)))
        box(navy, (0.1, 0.1, 0.36), (1.5, 1.5, top + 0.14), bevel=0.02)
        box(navy, (0.28, 0.1, 0.1), (1.5, 1.5, top + 0.18), bevel=0.02)
    move(made_by(king), turned((1.86, 1.5, 0.14), 80 * max(0, (k - 0.8) / 0.2), "Y"))
    for n, (x, y) in enumerate(((-0.5, -1.5), (0.5, -1.5))):
        z = 0.14 + 0.3 * hop(0.05 + 0.12 * n, 0.2)
        ball(gold, 0.2, (x, y, lathe(gold, (x, y, z), ((0.33, 0.28, 0.13), (0.22, 0.12, 0.36))) + 0.1))
    light_and_camera(scene, target=(0, 0, 0.55), distance=8.5, height=5.6, side=-3.2)
    render(scene, "chess")


def lab():
    scene = new_scene()
    glass, juice = material("glass", "#dff3f4", 0.1), material("juice", PINK, 0.25)
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=1.15, radius2=0.95, depth=0.45, location=(-0.2, 0, 0.25))
    finish(bpy.context.object, juice, 0.06)
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=0.95, radius2=0.3, depth=1.35, location=(-0.2, 0, 1.15))
    finish(bpy.context.object, glass, 0.03)
    cylinder(glass, 0.3, 0.8, (-0.2, 0, 2.15))
    cylinder(glass, 0.4, 0.12, (-0.2, 0, 2.55), bevel=0.05)
    for k, (x, z, r, shade) in enumerate(((-0.3, 3.0, 0.2, PINK), (0.15, 3.45, 0.27, YELLOW), (-0.45, 3.75, 0.17, TEAL))):
        if T is not None:       # bubbles rise out of the neck, one after another, and grow
            t = (T + k / 3) % 1
            x, z, r = -0.2 + 0.28 * math.sin(6 * t + 2 * k) * t, 2.45 + 1.7 * t, r * (0.35 + 0.9 * t) * min(1, (1 - t) / 0.1)
        if r > 0.02:
            ball(material("bubble", shade, 0.2), r, (x, 0, z))
    box(material("pencil", YELLOW, 0.5), (0.22, 0.22, 1.9), (1.55, 0, 1.15), bevel=0.03)
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.155, depth=0.35, location=(1.55, 0, 0.03), rotation=(math.pi, 0, math.pi / 4))
    finish(bpy.context.object, material("tip", "#f4d9b8", 0.6), smooth=False)
    box(material("rubber", PINK, 0.6), (0.23, 0.23, 0.25), (1.55, 0, 2.2), bevel=0.04)
    light_and_camera(scene, target=(0.2, 0, 1.8), distance=9.5, height=3.0, side=-2.0)
    render(scene, "lab")


# Small pictures for the tabs and buttons. They are shown at about 26 points, so each is one
# bold shape seen nearly from the front.
def small(name, build):
    def make():
        scene = new_scene(size=256)
        build()
        light_and_camera(scene, target=(0, 0, 1.0), distance=8.0, height=1.9, side=-1.0, lens=80)
        render(scene, name)
    return make


def icon_ideas():
    ball(material("bulb", YELLOW, 0.2), 0.85, (0, 0, 1.4), squash=(1, 1, 1.08))
    for k in range(3):
        cylinder(material("cap", GREY, 0.3), 0.4 - 0.05 * k, 0.16, (0, 0, 0.5 - 0.17 * k))


def icon_watch():
    ball(material("eye", "#a9d3f5", 0.25), 1.05, (0, 0, 1), squash=(1.1, 0.6, 0.72))
    ball(material("iris", TEAL, 0.2), 0.52, (0, -0.46, 1), squash=(1, 0.4, 1))
    ball(material("pupil", "#12282c", 0.1), 0.27, (0, -0.63, 1), squash=(1, 0.4, 1))


def icon_inside():
    wire = material("wire", GREY, 0.4)
    spots = [(-0.8, 1.6), (-0.8, 0.4), (0.8, 1.0)]
    for a in spots[:2]:
        tube(wire, [(a[0], 0, a[1]), (0.8, 0, 1.0)], 0.09)
    for (x, z), shade in zip(spots, (ORANGE, YELLOW, TEAL)):
        ball(material("node", shade, 0.25), 0.42, (x, 0, z))


def icon_scores():
    for x, tall, shade in ((-0.72, 0.8, ORANGE), (0, 1.35, YELLOW), (0.72, 1.95, TEAL)):
        box(material("bar", shade, 0.35), (0.56, 0.56, tall), (x, 0, 0.05 + tall / 2), bevel=0.1)


def icon_test():
    glass = material("glass", "#a9d3f5", 0.15)
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=0.95, radius2=0.72, depth=0.6, location=(0, 0, 0.35))
    finish(bpy.context.object, material("juice", PINK, 0.25), 0.08)
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=0.72, radius2=0.28, depth=0.75, location=(0, 0, 1.0))
    finish(bpy.context.object, glass, 0.03)
    cylinder(glass, 0.28, 0.5, (0, 0, 1.6))
    cylinder(glass, 0.38, 0.12, (0, 0, 1.87), bevel=0.05)


def icon_tries():
    tube(material("pole", GREY, 0.4), [(-0.6, 0, 0), (-0.6, 0, 2.1)], 0.1)
    box(material("flag", ORANGE, 0.35), (1.35, 0.16, 0.9), (0.15, 0, 1.55), bevel=0.07)


def icon_quiz():
    ball(material("bubble", PURPLE, 0.3), 1.0, (0, 0, 1.1), squash=(1.05, 0.5, 0.88))
    bpy.ops.mesh.primitive_cone_add(radius1=0.3, depth=0.7, location=(-0.55, 0, 0.25), rotation=(0, math.radians(205), 0))
    finish(bpy.context.object, material("bubble", PURPLE, 0.3))
    words(material("ink", "#ffffff", 0.5), "?", (0, -0.55, 1.1), 1.5)


def icon_design():
    for x, z, shade in ((-0.7, 1.35, ORANGE), (0, 0.65, TEAL), (0.7, 1.55, YELLOW)):
        tube(material("rail", GREY, 0.4), [(x, 0, 0.1), (x, 0, 1.95)], 0.09)
        ball(material("knob", shade, 0.25), 0.33, (x, -0.1, z))


# Pictures for the groups of the Settings screen and for what is set in them.
def person(at, size, shade):
    x, y, z = at
    ball(material("head", shade, 0.3), 0.46 * size, (x, y, z + 0.62 * size))
    ball(material("body", shade, 0.3), 0.78 * size, (x, y, z - 0.42 * size), squash=(1, 0.6, 0.62))


def icon_you():
    person((0, 0, 1.0), 1.15, TEAL)


def icon_profiles():
    person((0.5, 0.3, 1.08), 0.85, "#8fb8ff")
    person((-0.35, -0.2, 0.92), 1.0, TEAL)


def icon_goals():
    """A target with an arrow in its middle."""
    for k, (radius, shade) in enumerate(((1.1, "#e0457b"), (0.78, "#ffffff"), (0.46, "#e0457b"))):
        cylinder(material(f"ring{k}", shade, 0.35), radius, 0.2 + 0.08 * k, (0, 0, 1.0), rotation=(math.pi / 2, 0, 0), bevel=0.04)
    ball(material("middle", YELLOW, 0.25), 0.2, (0, -0.26, 1.0))


def icon_look():
    """A painter's palette."""
    cylinder(material("board", "#d9a066", 0.45), 1.1, 0.22, (0, 0, 1.0), rotation=(math.pi / 2, 0, 0), bevel=0.08).scale = (1, 0.82, 1)
    for (x, z), shade in zip(((-0.55, 1.3), (0.05, 1.5), (0.62, 1.22), (0.55, 0.62)), (ORANGE, YELLOW, TEAL, BLUE)):
        ball(material("paint", shade, 0.25), 0.22, (x, -0.14, z), squash=(1, 0.5, 1))
    ball(material("hole", "#5b3a1c", 0.5), 0.2, (-0.38, -0.1, 0.66), squash=(1, 0.5, 1))


def icon_colours():
    """Three colours that overlap."""
    for (x, z), shade in zip(((0, 1.42), (-0.42, 0.72), (0.42, 0.72)), ("#e0457b", TEAL, YELLOW)):
        ball(material("colour", shade, 0.25), 0.62, (x, 0, z), squash=(1, 0.45, 1))


def icon_captions():
    """Words under a picture: a panel with two lines of text."""
    box(material("panel", "#24356b", 0.4), (2.1, 0.24, 1.5), (0, 0, 1.0), bevel=0.14)
    for z, wide in ((1.2, 1.5), (0.78, 1.05)):
        box(material("words", "#ffffff", 0.35), (wide, 0.12, 0.2), (-(1.5 - wide) / 2, -0.14, z), bevel=0.06)


def speaker(shade):
    m = material("speaker", shade, 0.3)
    box(m, (0.5, 0.4, 0.62), (-0.72, 0, 1.0), bevel=0.08)
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.26, radius2=0.86, depth=0.7, location=(-0.22, 0, 1.0), rotation=(0, math.pi / 2, 0))
    finish(bpy.context.object, m, 0.05)


def icon_speaker():
    """A loudspeaker that is silent just now: read aloud is on, and waits to be asked."""
    speaker(BLUE)


def icon_voice():
    """A loudspeaker with its waves: the voice, and sound that is on."""
    speaker(BLUE)
    wave = material("wave", TEAL, 0.3)
    for radius in (0.5, 0.86):
        tube(wave, [(0.28 + radius * math.cos(a), 0, 1.0 + radius * math.sin(a)) for a in (math.radians(d) for d in range(-48, 49, 8))], 0.085)


def icon_mute():
    """A loudspeaker that is crossed out: everything is quiet."""
    speaker("#8a979b")
    cross = material("cross", "#e0457b", 0.3)
    for turn in (-1, 1):
        tube(cross, [(0.5, -0.1, 1.0 - 0.42 * turn), (1.14, -0.1, 1.0 + 0.42 * turn)], 0.11)


def icon_sounds():
    """A note of music."""
    m = material("note", PURPLE, 0.3)
    for x, z in ((-0.5, 0.42), (0.62, 0.62)):
        ball(m, 0.4, (x, 0, z), squash=(1.15, 0.7, 0.85))
        tube(m, [(x + 0.38, 0, z), (x + 0.38, 0, z + 1.3)], 0.08)
    tube(m, [(-0.12, 0, 1.72), (1.0, 0, 1.92)], 0.16)


def cloud(shade, at=(0, 0, 1.0), size=1.0):
    x, y, z = at
    m = material("cloud", shade, 0.35)
    for dx, dz, radius in ((-0.6, -0.1, 0.46), (0.0, 0.22, 0.62), (0.62, -0.06, 0.5), (0.0, -0.22, 0.5), (-0.3, -0.24, 0.42), (0.34, -0.24, 0.44)):
        ball(m, radius * size, (x + dx * size, y, z + dz * size), squash=(1, 0.6, 1))


def up_arrow(shade, at, size=1.0, way=1):
    slab(material("arrow", shade, 0.3), at, [(a * size * way, b * size * way) for a, b in ((0, 0.52), (0.42, 0.06), (0.16, 0.06), (0.16, -0.5), (-0.16, -0.5), (-0.16, 0.06), (-0.42, 0.06))], 0.14, 0.03)


def icon_backup():
    """A box that keeps things safe, with an arrow into it."""
    box(material("box", "#d9a066", 0.45), (1.9, 0.8, 1.05), (0, 0, 0.62), bevel=0.1)
    box(material("lid", "#b9783a", 0.45), (2.1, 0.9, 0.3), (0, 0, 1.24), bevel=0.08)
    up_arrow(TEAL, (0, -0.5, 1.75), 0.95, -1)


def icon_cloud():
    """A cloud with an arrow up into it: the backup in Google Drive."""
    cloud("#8fb8ff", (0, 0, 1.1), 1.25)
    up_arrow("#ffffff", (0, -0.5, 1.02), 0.82)


def icon_motion():
    """A ball that moves, with the lines it leaves behind."""
    ball(material("ball", ORANGE, 0.25), 0.62, (0.45, 0, 1.0))
    line = material("line", GREY, 0.4)
    for z, long in ((1.42, 0.7), (1.0, 1.0), (0.58, 0.7)):
        tube(line, [(-0.35 - long, 0, z), (-0.35, 0, z)], 0.09)


def phone(at, turn=0.0, screen="#a9d3f5"):
    def build():
        box(material("phone", "#24356b", 0.35), (1.15, 0.2, 2.0), (0, 0, 0), bevel=0.14)
        box(material("screen", screen, 0.2), (0.92, 0.08, 1.6), (0, -0.1, 0.04), bevel=0.06)
    move(made_by(build), Matrix.Translation(at) @ turned((0, 0, 0), turn, "Y"))


def icon_turn():
    """A phone held upright and one on its side."""
    phone((-0.5, 0.2, 1.1), 0, "#a9d3f5")
    phone((0.42, -0.25, 0.62), 90, "#ffd23f")


def icon_screen():
    """A phone whose screen stays lit."""
    phone((0, 0, 1.0), 0, "#fff3b0")
    sun = material("sun", "#ffb300", 0.25)
    ball(sun, 0.26, (0, -0.2, 1.04), squash=(1, 0.5, 1))
    for k in range(8):
        a = k * math.pi / 4
        ball(sun, 0.075, (0.44 * math.cos(a), -0.2, 1.04 + 0.44 * math.sin(a)), squash=(1, 0.5, 1))


def icon_name():
    """A name tag."""
    box(material("tag", "#e0457b", 0.35), (2.0, 0.22, 1.4), (0, 0, 1.0), bevel=0.14)
    box(material("paper", "#ffffff", 0.35), (1.7, 0.1, 0.78), (0, -0.12, 0.84), bevel=0.06)
    box(material("line", "#24356b", 0.4), (1.1, 0.08, 0.16), (0, -0.18, 0.84), bevel=0.05)


def icon_settings():
    m = material("gear", BLUE, 0.3)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.62, minor_radius=0.26, location=(0, 0, 1), rotation=(math.pi / 2, 0, 0), major_segments=64, minor_segments=24)
    finish(bpy.context.object, m)
    for k in range(8):
        a = k * math.pi / 4
        box(m, (0.34, 0.42, 0.34), (0.95 * math.cos(a), 0, 1 + 0.95 * math.sin(a)), bevel=0.06).rotation_euler = (0, -a, 0)


def slab(mat, at, shape, depth=0.2, bevel=0.05):
    """A flat shape with some thickness. `shape` is its outline, clockwise, as (x, z) points."""
    n, (x, y, z) = len(shape), at
    data = bpy.data.meshes.new("slab")
    data.from_pydata([(x + a, y + d, z + b) for d in (-depth / 2, depth / 2) for a, b in shape], [], [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))] + [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)])
    data.validate()
    obj = bpy.data.objects.new("slab", data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    return finish(obj, mat, bevel, smooth=False)


def rounded(points, steps=6):
    """A smooth closed line through the points."""
    out, n = [], len(points)
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k) % n] for k in (-1, 0, 1, 2))
        for s in range(steps):
            t = s / steps
            out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(p0, p1, p2, p3)))
    return out


FIRE = [(0, 0), (-0.5, 0.09), (-0.8, 0.45), (-0.74, 0.88), (-0.5, 1.22), (-0.4, 0.98), (-0.26, 1.4), (0.06, 2.0), (0.2, 1.55), (0.56, 1.15), (0.8, 0.72), (0.74, 0.33), (0.45, 0.07)]


def flame(at=(0, 0, 0), size=1.0):
    x, y, z = at
    for shade, k, near in (("#ff6a1a", 1.0, 0.0), ("#ffd23f", 0.55, -0.14)):
        slab(material("fire", shade, 0.35), (x, y + near * size - (0 if k == 1 else 0.04), z + (0 if k == 1 else 0.07 * size)), rounded([(a * size * k, b * size * k) for a, b in FIRE]), 0.3 * size, 0.05 * size)


def star(mat, at, size, depth=0.2):
    points = [((size if k % 2 == 0 else size * 0.46) * math.sin(k * math.pi / 5), (size if k % 2 == 0 else size * 0.46) * math.cos(k * math.pi / 5)) for k in range(10)]
    data = bpy.data.meshes.new("star")
    data.from_pydata([(at[0] + x, at[1] + y, at[2] + z) for y in (-depth / 2, depth / 2) for x, z in points], [], [tuple(range(10)), tuple(range(19, 9, -1))] + [(k, 10 + k, 10 + (k + 1) % 10, (k + 1) % 10) for k in range(10)])
    obj = bpy.data.objects.new("star", data)
    bpy.context.collection.objects.link(obj)
    return finish(obj, mat, 0.05, smooth=False)


def ribbon_mark(mat, at, wide, tall):
    """A bookmark: a strip with a notch cut out of its lower end."""
    return slab(mat, at, [(-wide / 2, tall / 2), (wide / 2, tall / 2), (wide / 2, -tall / 2), (0, -tall / 2 + wide * 0.42), (-wide / 2, -tall / 2)], 0.26)


BOLT = [(0.18, 0.78), (-0.42, -0.08), (-0.04, -0.08), (-0.2, -0.78), (0.42, 0.14), (0.04, 0.14)]


def icon_streak():
    """Days in a row: a processor that stays switched on, with a signal in its middle."""
    pin = material("pin", "#c9d3d6", 0.3)
    for k in (-1, 0, 1):
        for side in (-1, 1):
            box(pin, (0.34, 0.16, 0.2), (side * 1.02, 0, 1.0 + 0.5 * k), bevel=0.04)
            box(pin, (0.2, 0.16, 0.34), (0.5 * k, 0, 1.0 + side * 1.02), bevel=0.04)
    box(material("chip", "#2b4a8f", 0.35), (1.75, 0.3, 1.75), (0, 0, 1.0), bevel=0.16)
    box(material("core", "#16c6c0", 0.25), (1.28, 0.12, 1.28), (0, -0.14, 1.0), bevel=0.1)
    slab(material("signal", "#ffd23f", 0.2), (0, -0.26, 1.0), [(a * 0.78, b * 0.78) for a, b in BOLT], 0.14, 0.03)


def icon_points():
    """Points: a token, six-sided, with a neuron on its face."""
    bpy.ops.mesh.primitive_cylinder_add(radius=1.08, depth=0.3, location=(0, 0, 1.0), vertices=6, rotation=(math.pi / 2, 0, 0))
    finish(bpy.context.object, material("token", "#ff9d2e", 0.3), 0.07, smooth=False)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.8, depth=0.12, location=(0, -0.13, 1.0), vertices=6, rotation=(math.pi / 2, 0, 0))
    finish(bpy.context.object, material("face", "#ffd23f", 0.25), 0.04, smooth=False)
    wire = material("mark", "#b35a00", 0.4)
    for a in (90, 210, 330):
        x, z = 0.46 * math.cos(math.radians(a)), 0.46 * math.sin(math.radians(a))
        tube(wire, [(0, -0.2, 1.0), (x, -0.2, 1.0 + z)], 0.06)
        ball(wire, 0.13, (x, -0.2, 1.0 + z))
    ball(material("node", "#ffffff", 0.2), 0.2, (0, -0.22, 1.0))


def icon_bookmark():
    ribbon_mark(material("mark", "#e0457b", 0.35), (0, 0, 1), 1.25, 1.95)


def icon_badges():
    for side in (-1, 1):
        box(material("ribbon", BLUE, 0.45), (0.42, 0.1, 1.1), (side * 0.35, 0.05, 1.75), bevel=0.03).rotation_euler = (0, side * 0.35, 0)
    cylinder(material("gold", "#ffc93c", 0.25), 0.78, 0.24, (0, 0, 0.8), rotation=(math.pi / 2, 0, 0), bevel=0.07)
    star(material("star", "#fff6dc", 0.3), (0, -0.16, 0.8), 0.48)


def icon_reminder():
    m = material("bell", "#ffc93c", 0.25)
    ball(m, 0.72, (0, 0, 1.25), squash=(1, 0.9, 1.05))
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=1.0, radius2=0.7, depth=0.75, location=(0, 0, 0.85))
    finish(bpy.context.object, m, 0.08)
    ball(material("clapper", ORANGE, 0.3), 0.24, (0, -0.05, 0.38))
    ball(m, 0.17, (0, 0, 2.05))


# The badges: a medal with a coloured face and one sign on it.
def medal(shade, sign, metal="#ffc93c"):
    def build():
        gold = material("metal", metal, 0.2)
        cylinder(gold, 1.15, 0.26, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.09)
        cylinder(material("face", shade, 0.35), 0.92, 0.32, (0, 0, 1), rotation=(math.pi / 2, 0, 0), bevel=0.04)
        sign()
    return build


def digit(text, size=1.15, z=1.0):
    return lambda: words(material("sign", "#ffffff", 0.4), text, (0, -0.2, z), size)


def chip_with(text):
    """The sign of a streak badge: the processor that stays switched on, with the number of days on it."""
    def sign():
        pin = material("pin", "#c9d3d6", 0.3)
        for k in (-1, 0, 1):
            for side in (-1, 1):
                box(pin, (0.2, 0.1, 0.11), (side * 0.6, -0.2, 1.0 + 0.3 * k), bevel=0.02)
                box(pin, (0.11, 0.1, 0.2), (0.3 * k, -0.2, 1.0 + side * 0.6), bevel=0.02)
        box(material("chip", "#f2f6f8", 0.35), (1.04, 0.16, 1.04), (0, -0.22, 1.0), bevel=0.09)
        box(material("core", "#16c6c0", 0.25), (0.8, 0.08, 0.8), (0, -0.3, 1.0), bevel=0.06)
        words(material("sign", "#12282c", 0.5), text, (0.0, -0.36, 1.0), 0.62 if len(text) == 1 else 0.46)
    return sign


FLASK = [(-0.16, 0.66), (0.16, 0.66), (0.16, 0.2), (0.6, -0.5), (0.5, -0.64), (-0.5, -0.64), (-0.6, -0.5), (-0.16, 0.2)]


def flask_with(mark):
    """The sign of a lab badge: a flask, with a number, a star or a tick on it."""
    def sign():
        slab(material("flask", "#ffffff", 0.3), (0, -0.2, 1.02), FLASK, 0.14, 0.04)
        box(material("rim", "#ffffff", 0.3), (0.5, 0.16, 0.1), (0, -0.2, 1.7), bevel=0.03)
        if mark == "star":
            star(material("mark", "#ffb300", 0.3), (0, -0.32, 0.78), 0.3, 0.08)
        elif mark == "tick":
            tube(material("mark", "#1f8a5b", 0.4), [(-0.24, -0.32, 0.8), (-0.06, -0.32, 0.62), (0.26, -0.32, 0.98)], 0.075)
        else:
            words(material("mark", "#12282c", 0.5), mark, (0, -0.3, 0.76), 0.5 if len(mark) == 1 else 0.36 if len(mark) == 2 else 0.27)
    return sign


def target_with(text):
    """The sign of a badge for being right at the first try: a target, hit in the middle, with how many."""
    def sign():
        for k, (radius, shade) in enumerate(((0.78, "#ffffff"), (0.62, "#e8413c"), (0.46, "#ffffff"))):
            cylinder(material("ring", shade, 0.35), radius, 0.12, (0, -0.14 - 0.06 * k, 1.0), rotation=(math.pi / 2, 0, 0), bevel=0.03)
        words(material("mark", "#12282c", 0.5), text, (0, -0.36, 1.0), 0.66 if len(text) == 1 else 0.5)
    return sign


def curve_with(text):
    """The sign of a badge for a row of perfect first tries: a loss curve that falls to nothing, with how many."""
    def sign():
        tube(material("axis", "#c9d3d6", 0.4), [(-0.62, -0.2, 1.52), (-0.62, -0.2, 0.56), (0.62, -0.2, 0.56)], 0.045)
        tube(material("curve", "#ffc93c", 0.25), [(-0.5 + 1.08 * k / 24, -0.26, 0.64 + 0.86 * math.exp(-3.4 * k / 24)) for k in range(25)], 0.075)
        words(material("mark", "#ffffff", 0.4), text, (0.2, -0.24, 1.2), 0.74 if len(text) == 1 else 0.6)
    return sign


def cap_sign():
    m = material("cap", "#ffffff", 0.5)
    slab(m, (0, -0.2, 0.86), [(-0.4, 0.16), (0.4, 0.16), (0.4, -0.22), (0, -0.36), (-0.4, -0.22)], 0.16)
    slab(m, (0, -0.32, 1.18), [(0, 0.36), (0.8, 0.02), (0, -0.32), (-0.8, 0.02)], 0.12, 0.03)
    tube(material("tassel", "#ffc93c", 0.3), [(0, -0.42, 1.2), (0.62, -0.42, 1.16), (0.64, -0.42, 0.66)], 0.045)


def bulb_sign():
    ball(material("bulb", "#ffe27a", 0.2), 0.42, (0, -0.2, 1.15), squash=(1, 0.5, 1.08))
    box(material("neck", "#ffffff", 0.4), (0.3, 0.2, 0.26), (0, -0.24, 0.64), bevel=0.05)


BADGES = {
    "first": medal("#2f7de1", bulb_sign), "perfect": medal("#e0457b", lambda: star(material("sign", "#ffffff", 0.35), (0, -0.2, 1.0), 0.66)),
    "streak3": medal("#24356b", chip_with("3"), "#d7dee4"), "streak7": medal("#24356b", chip_with("7")), "streak30": medal("#5b2bb0", chip_with("30")),
    "level0": medal("#12a594", lambda: tube(material("sign", "#ffffff", 0.4), [(-0.42, -0.22, 1.02), (-0.1, -0.22, 0.68), (0.46, -0.22, 1.36)], 0.11)),
    **{f"level{n}": medal(shade, digit(str(n))) for n, shade in zip(range(1, 8), ("#2f7de1", "#ef8a2b", "#7a4fd0", "#1f8a5b", "#e0518d", "#0e5a5e", "#b4530a"))},
    "maker": medal("#7a4fd0", lambda: (tube(material("sign", "#ffffff", 0.35), [(-0.28, -0.24, 0.62), (0.2, -0.24, 1.26)], 0.1), tube(material("sign", "#ffffff", 0.35), [(0.32 + 0.2 * math.cos(a), -0.24, 1.42 + 0.2 * math.sin(a)) for a in (math.radians(d) for d in range(75, 380, 15))], 0.085))),
    "reader": medal("#c0392b", lambda: ribbon_mark(material("sign", "#ffffff", 0.35), (0, -0.2, 1.0), 0.6, 1.0)),
    "all": medal("#24356b", cap_sign),
    "lab1": medal("#12a594", flask_with("1"), "#d7dee4"), "lab5": medal("#2f7de1", flask_with("5")), "labSharp": medal("#e0457b", flask_with("star")), "labAll": medal("#5b2bb0", flask_with("tick")),
    "labLeap": medal("#24356b", flask_with("x2")), "labMaster": medal("#b4530a", flask_with("PRO")),
    "once1": medal("#2f7de1", target_with("1"), "#d7dee4"), "once5": medal("#12a594", target_with("5")), "once15": medal("#7a4fd0", target_with("15")), "once30": medal("#24356b", target_with("30")),
    "row3": medal("#0e5a5e", curve_with("3"), "#d7dee4"), "row5": medal("#a23a8f", curve_with("5")), "row10": medal("#1c2333", curve_with("10")),
}

def icon_target():
    """A target hit in the middle: all right at the first try."""
    for k, (radius, shade) in enumerate(((1.05, "#e8413c"), (0.8, "#ffffff"), (0.55, "#e8413c"), (0.28, "#ffc93c"))):
        cylinder(material("ring", shade, 0.35), radius, 0.24, (0, -0.08 * k, 1.0), rotation=(math.pi / 2, 0, 0), bevel=0.05)
    tube(material("shaft", "#12282c", 0.4), [(0.04, -0.4, 1.02), (0.78, -1.0, 1.62)], 0.05)
    slab(material("feather", "#2f7de1", 0.35), (0.86, -1.05, 1.68), [(-0.2, -0.06), (0.08, 0.22), (0.3, 0.26), (0.24, 0.02), (-0.06, -0.2)], 0.06, 0.02)


def icon_lock():
    """A padlock, for a lesson that is not open yet."""
    body = material("lock", GREY, 0.35)
    box(body, (1.5, 0.6, 1.15), (0, 0, 0.62), bevel=0.16)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.48, minor_radius=0.13, location=(0, 0, 1.25), rotation=(math.pi / 2, 0, 0), major_segments=64, minor_segments=24)
    finish(bpy.context.object, material("shackle", "#8a979b", 0.25))
    ball(material("hole", "#12282c", 0.3), 0.16, (0, -0.3, 0.72), squash=(1, 0.5, 1))
    box(material("hole", "#12282c", 0.3), (0.1, 0.08, 0.3), (0, -0.31, 0.52), bevel=0.03)


def star_shape(outer=1.0, inner=0.45):
    return [((outer if k % 2 == 0 else inner) * math.sin(k * math.pi / 5), (outer if k % 2 == 0 else inner) * math.cos(k * math.pi / 5)) for k in range(10)]


def icon_star():
    """A star, as a lesson earns them in its quiz."""
    slab(material("star", YELLOW, 0.25), (0, 0, 1.0), star_shape(), depth=0.34, bevel=0.09)


def icon_star_off():
    """The place of a star that is not earned yet."""
    slab(material("star off", "#b9c6c9", 0.5), (0, 0, 1.0), star_shape(), depth=0.34, bevel=0.09)


def icon_challenge():
    """A mountain top with a flag: the challenge quiz of a lesson."""
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=1.15, depth=1.5, location=(0, 0, 0.75), rotation=(0, 0, math.pi / 4))
    finish(bpy.context.object, material("rock", PURPLE, 0.45), 0.05, smooth=False)
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.42, depth=0.55, location=(0, 0, 1.24), rotation=(0, 0, math.pi / 4))
    finish(bpy.context.object, material("snow", "#ffffff", 0.4), 0.03, smooth=False)
    tube(material("pole", GREY, 0.4), [(0, 0, 1.45), (0, 0, 2.15)], 0.05)
    box(material("flag", ORANGE, 0.35), (0.55, 0.08, 0.34), (0.3, 0, 1.98), bevel=0.04)


# One emblem for each level of the way, each showing what the level is about.
def emblem0():
    """Start here: one neuron, lit, with its first connections."""
    wire = material("wire", GREY, 0.4)
    for x, z in ((-1.0, 1.75), (1.0, 1.75), (-1.0, 0.25), (1.0, 0.25)):
        tube(wire, [(0, 0, 1.0), (x, 0, z)], 0.07)
        ball(material("end", TEAL, 0.3), 0.2, (x, 0, z))
    ball(material("neuron", YELLOW, 0.2), 0.62, (0, -0.05, 1.0))


def emblem1():
    """First models: a line found through dots."""
    for (x, z), shade in zip(((-0.95, 0.35), (-0.4, 1.0), (0.2, 0.95), (0.75, 1.75), (-0.1, 0.3), (0.95, 1.2)), (ORANGE, TEAL, ORANGE, TEAL, TEAL, ORANGE)):
        ball(material("dot", shade, 0.3), 0.2, (x, 0, z))
    tube(material("line", BLUE, 0.3), [(-1.15, -0.1, 0.25), (1.15, -0.1, 1.85)], 0.1)


def emblem2():
    """Pictures: a grid of dots, some of them lit."""
    lit = {(0, 2), (1, 1), (1, 2), (2, 0), (1, 0)}
    for i in range(3):
        for j in range(3):
            box(material("on" if (i, j) in lit else "off", YELLOW if (i, j) in lit else "#2b6f78", 0.35), (0.6, 0.3, 0.6), (-0.68 + 0.68 * i, 0, 0.32 + 0.68 * j), bevel=0.08)


def emblem3():
    """Language: letters in a speech bubble."""
    bubble = material("bubble", PURPLE, 0.3)
    ball(bubble, 1.0, (0, 0, 1.15), squash=(1.15, 0.5, 0.85))
    bpy.ops.mesh.primitive_cone_add(radius1=0.3, depth=0.7, location=(-0.6, 0, 0.3), rotation=(0, math.radians(205), 0))
    finish(bpy.context.object, bubble)
    words(material("ink", "#ffffff", 0.5), "Aa", (0, -0.55, 1.15), 1.05)


def emblem4():
    """Learning by doing: a stick to steer with, and the reward."""
    box(material("base", "#2b6f78", 0.4), (1.7, 1.0, 0.4), (0, 0, 0.25), bevel=0.12)
    tube(material("stick", GREY, 0.3), [(0, 0, 0.4), (0.25, 0, 1.45)], 0.11)
    ball(material("knob", "#e2513b", 0.25), 0.36, (0.3, 0, 1.6))
    ball(material("button", YELLOW, 0.3), 0.17, (-0.55, -0.3, 0.47), squash=(1, 1, 0.6))


def emblem5():
    """Making new things: a wand that makes a star."""
    tube(material("wand", "#12282c", 0.35), [(-0.95, 0, 0.2), (0.25, 0, 1.4)], 0.1)
    tube(material("tip", "#ffffff", 0.3), [(0.1, 0, 1.25), (0.25, 0, 1.4)], 0.11)
    slab(material("spark", YELLOW, 0.25), (0.6, 0, 1.6), star_shape(0.55, 0.25), depth=0.24, bevel=0.06)
    for x, z in ((-0.5, 1.7), (1.05, 0.8), (-0.1, 2.0)):
        ball(material("glint", PINK, 0.3), 0.1, (x, 0, z))


def emblem6():
    """How chatbots work: a question and its answer."""
    for x, z, shade, flip in ((-0.35, 1.45, TEAL, -1), (0.4, 0.75, ORANGE, 1)):
        ball(material(f"bubble{flip}", shade, 0.3), 0.75, (x, 0.2 * flip, z), squash=(1.2, 0.45, 0.72))
        for k in (-1, 0, 1):
            ball(material("dot", "#ffffff", 0.4), 0.09, (x + 0.3 * k, 0.2 * flip - 0.36, z))


def emblem7():
    """Real projects: a toolbox."""
    box(material("box", "#e2513b", 0.4), (1.9, 0.95, 0.95), (0, 0, 0.55), bevel=0.1)
    box(material("lid", "#b93c2a", 0.4), (1.98, 1.02, 0.3), (0, 0, 1.12), bevel=0.08)
    tube(material("handle", GREY, 0.3), [(-0.45, 0, 1.25), (-0.45, 0, 1.7), (0.45, 0, 1.7), (0.45, 0, 1.25)], 0.09)
    box(material("clasp", YELLOW, 0.3), (0.32, 0.1, 0.3), (0, -0.5, 0.95), bevel=0.04)


ICONS = [icon_target, icon_streak, icon_points, icon_you, icon_profiles, icon_goals, icon_look, icon_colours, icon_captions, icon_speaker, icon_voice, icon_mute, icon_sounds, icon_backup, icon_cloud, icon_motion, icon_turn, icon_screen, icon_name, icon_bookmark, icon_badges, icon_reminder, icon_ideas, icon_watch, icon_inside, icon_scores, icon_test, icon_tries, icon_quiz, icon_design, icon_settings, icon_lock, icon_star, icon_star_off, icon_challenge, emblem0, emblem1, emblem2, emblem3, emblem4, emblem5, emblem6, emblem7]
# Props that are not tied to a lesson.
def prop(name, build, **camera):
    def make():
        scene = new_scene()
        build()
        if SHAPES:
            return save_shape(name)
        light_and_camera(scene, **{**dict(target=(0, 0, 1.1), distance=8.5, height=2.6, side=-1.8, lens=70), **camera})
        render(scene, name)
    return make


def chest():
    """A treasure chest that opens, with stars flying out."""
    wood, gold = material("wood", "#b5652b", 0.5), material("gold", "#ffc93c", 0.2)
    g = there()
    box(wood, (2.3, 1.4, 0.95), (0, 0, 0.48), bevel=0.08)
    box(material("inside", "#ffe27a", 0.5), (2.05, 1.15, 0.1), (0, 0, 0.93), bevel=0.02)
    for x in (-0.85, 0.85):
        box(gold, (0.2, 1.46, 1.0), (x, 0, 0.48), bevel=0.04)
    # The lid is half a barrel, hinged at the back.
    def half(mat, radius, long, x):
        shape = [(-radius * math.cos(a), radius * math.sin(a)) for a in (k * math.pi / 20 for k in range(21))]
        move(made_by(lambda: slab(mat, (0, 0, 0), shape, long, 0.03)), Matrix.Translation((x, 0, 0.96)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))
    def lid():
        half(wood, 0.7, 2.3, 0)
        for x in (-0.85, 0.85):
            half(gold, 0.75, 0.2, x)
        box(gold, (0.42, 0.12, 0.46), (0, -0.74, 0.95), bevel=0.05)
    move(made_by(lid), turned((0, 0.7, 0.96), -68 * g, "X"))
    for k, shade in enumerate(("#ffc93c", "#ff7d92", "#7fd6cf", "#ffc93c", "#8f7bff")):
        if g > 0.15:
            a = math.radians(28 + 31 * k)
            far = 1.6 * (g - 0.1)
            star(material("star", shade, 0.3), (far * 1.05 * math.cos(a), -0.35, 1.05 + far * 0.95 * math.sin(a)), 0.27 * min(1, g * 1.3), 0.14)


def trophy():
    gold = material("gold", "#ffc93c", 0.15)
    def cup():
        for z, r1, r2, tall in ((1.95, 0.55, 0.85, 1.0), (1.3, 0.16, 0.55, 0.32)):
            bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=r1, radius2=r2, depth=tall, location=(0, 0, z))
            finish(bpy.context.object, gold, 0.05)
        cylinder(gold, 0.15, 0.5, (0, 0, 0.95))
        cylinder(gold, 0.55, 0.16, (0, 0, 0.7), bevel=0.05)
        for side in (-1, 1):
            tube(gold, [(side * (0.7 + 0.45 * math.sin(a)), 0, 1.95 + 0.42 * math.cos(a)) for a in (k * math.pi / 14 for k in range(15))], 0.09)
        star(material("star", "#fff6dc", 0.3), (0, -0.78, 2.0), 0.34, 0.1)
    move(made_by(cup), turned((0, 0, 1), 16 * swing(), "Z"))
    box(material("foot", "#24356b", 0.35), (1.25, 1.0, 0.5), (0, 0, 0.36), bevel=0.08)
    for k, (x, z) in enumerate(((-1.35, 2.6), (1.4, 2.2), (-1.3, 1.2), (1.25, 3.0))):
        size = 0.24 * hop(0.1 + 0.22 * k, 0.34)
        if size > 0.03:
            star(material("spark", "#ffd95c", 0.3), (x, -0.2, z), size, 0.06)


def rocket():
    white, red = material("white", "#f4fbfb", 0.25), material("red", "#ff5f6d", 0.3)
    up = 0.35 * swing()
    def ship():
        ball(white, 0.62, (0, 0, 1.75), squash=(1, 1, 1.75))
        bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=0.47, radius2=0.02, depth=0.75, location=(0, 0, 2.72))
        finish(bpy.context.object, red, 0.04)
        ball(material("window", "#24356b", 0.15), 0.27, (0, -0.55, 1.95), squash=(1, 0.4, 1))
        ball(material("glass", "#7fd6ff", 0.1), 0.2, (0, -0.62, 1.95), squash=(1, 0.4, 1))
        for side in (-1, 1):
            slab(red, (side * 0.62, 0, 1.0), [(0, 0.55), (side * 0.42, -0.1), (side * 0.42, -0.5), (0, -0.1)] if side == 1 else [(0, 0.55), (0, -0.1), (-0.42, -0.5), (-0.42, -0.1)], 0.16)
        flicker = 1 + 0.22 * swing(6)
        for shade, wide, long in (("#ff8a1f", 0.34, 0.95), ("#ffd23f", 0.2, 0.62)):
            bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=wide, radius2=0.02, depth=long * flicker, location=(0, -0.02 if wide > 0.3 else -0.2, 0.66 - long * flicker / 2), rotation=(math.pi, 0, 0))
            finish(bpy.context.object, material("fire", shade, 0.4), 0.02)
    move(made_by(ship), Matrix.Translation((0, 0, up)) @ turned((0, 0, 1.6), 14 + 4 * swing(1, 0.25), "Y"))
    for k, (x, z) in enumerate(((-1.45, 2.6), (1.45, 1.1), (-1.2, 0.7), (1.5, 2.9))):
        star(material("star", "#ffc93c", 0.3), (x, 0.6, z), 0.15 * (1 + 0.35 * swing(2, 0.25 * k)), 0.06)


CAT = ("O.........O.", "OO.......OO.", "OPO.....OPO.", "OOOOOOOOOOO.", "OOOOOOOOOOO.", "OODOOOOODOO.", "OODOOOOODOO.", "OOOOWPWOOOO.", "WWOWWDWWOWW.", ".OOWDWDWOO..", "..OOOWOOO...", "............")
INKS = {"O": ORANGE, "P": PINK, "D": "#12282c", "W": "#ffffff", ".": "#bfe6f2"}


def snow(clear, side=0.27, seed=5):
    """A picture of small tiles, seen from the front. With `clear` 0 it is only noise, with 1 it is a cat."""
    import random
    dice = random.Random(seed)
    for r, line in enumerate(CAT):
        for c, ink in enumerate(line):
            grey, dx, dz, late = dice.random(), dice.gauss(0, 0.3), dice.gauss(0, 0.3), 0.35 * dice.random()
            t = min(1, max(0, (clear - late) / 0.65))
            t = t * t * (3 - 2 * t)
            a, b = f"{round(60 + 190 * grey):02x}" * 3, INKS[ink][1:]
            shade = "#" + "".join(f"{round(int(a[i:i + 2], 16) * (1 - t) + int(b[i:i + 2], 16) * t):02x}" for i in (0, 2, 4))
            box(material("tile", shade, 0.5), (side * 0.95, 0.14, side * 0.95), ((c - 5.5) * side + dx * (1 - t), 0.25 * (grey - 0.5) * (1 - t), 0.15 + (11.5 - r) * side + dz * (1 - t)), bevel=0.03)


def diffusion():
    scene = new_scene()
    snow(there(0.62))
    light_and_camera(scene, target=(0, 0, 1.7), distance=10.5, height=2.6, side=-1.8)
    render(scene, "diffusion")


def tree():
    """Marbles roll through three questions to the dish of their colour."""
    scene = new_scene()
    wire, t = material("wire", "#b9c9cc", 0.5), 0.2 if T is None else T * 2 % 1
    first = T is None or T < 0.5
    for a, b in (((0, 2.4), (-0.95, 1.35)), ((0, 2.4), (0.95, 1.35)), ((-0.95, 1.35), (-1.5, 0.35)), ((-0.95, 1.35), (-0.45, 0.35)), ((0.95, 1.35), (0.45, 0.35)), ((0.95, 1.35), (1.5, 0.35))):
        tube(wire, [(a[0], 0.2, a[1]), (b[0], 0.2, b[1])], 0.06)
    for x, z in ((0, 2.4), (-0.95, 1.35), (0.95, 1.35)):
        box(material("card", PURPLE, 0.35), (0.72, 0.5, 0.72), (x, 0.15, z), bevel=0.1)
        words(material("ink", "#ffffff", 0.5), "?", (x, -0.13, z), 0.62)
    for x, shade in ((-1.5, BLUE), (-0.45, ORANGE), (0.45, BLUE), (1.5, ORANGE)):
        cylinder(material("dish", shade, 0.4), 0.42, 0.16, (x, 0, 0.12), bevel=0.05)
    way = [(0, 3.2), (0, 2.4), (-0.95 if first else 0.95, 1.35), (-1.5 if first else 1.5, 0.4)]
    leg = min(2, int(t * 3.3))
    u = min(1, t * 3.3 - leg)
    x, z = (way[leg][i] + (way[leg + 1][i] - way[leg][i]) * u for i in (0, 1))
    ball(material("marble", BLUE if first else ORANGE, 0.15), 0.26, (x, -0.5, z))
    light_and_camera(scene, target=(0, 0, 1.55), distance=10.5, height=2.8, side=-1.8)
    render(scene, "tree")


def mix():
    """Three question cards that fan out and close again."""
    g = there()
    for k, shade in enumerate((ORANGE, TEAL, PINK)):
        def card():
            box(material("card", shade, 0.35), (1.25, 0.09, 1.75), (0, -0.14 * k, 1.05), bevel=0.05)
            words(material("ink", "#ffffff", 0.5), "?" if k < 2 else "!", (0, -0.14 * k - 0.07, 1.05), 1.2)
        move(made_by(card), Matrix.Translation((0.62 * (k - 1) * g, 0, 0.12 * (1 - abs(k - 1)) * g)) @ turned((0, 0, 0.2), 17 * (k - 1) * g, "Y"))


def ringing():
    parts = made_by(icon_reminder)
    move(parts, turned((0, 0, 2.05), 17 * swing(3) * (1 if T is None or T < 0.67 else 0), "Y"))


def dangling():
    move(made_by(icon_badges), turned((0, 0, 2.1), 13 * swing(), "Y"))


# The six pieces for the board of the chess lesson, seen from the front, in both colours.
KNIGHT = [(-0.5, 0.0), (-0.42, 0.3), (-0.16, 0.72), (-0.3, 0.78), (-0.62, 0.62), (-0.78, 0.74), (-0.72, 0.98), (-0.4, 1.36), (-0.2, 1.58), (-0.12, 1.82), (0.06, 1.6), (0.36, 1.36), (0.52, 0.95), (0.55, 0.45), (0.5, 0.0)]


def piece(kind, white):
    def build():
        mat, deep = (material("white", "#fff3da", 0.3), material("mark", "#24356b", 0.3)) if white else (material("black", "#2b3f7d", 0.3), material("mark", "#ffc93c", 0.3))
        foot = ((0.72, 0.66, 0.2), (0.56, 0.5, 0.14))
        if kind == "pawn":
            top = lathe(mat, (0, 0, 0), (*foot, (0.42, 0.2, 0.5), (0.36, 0.36, 0.08)))
            ball(mat, 0.38, (0, 0, top + 0.26))
        elif kind == "rook":
            top = lathe(mat, (0, 0, 0), (*foot, (0.46, 0.38, 0.75), (0.5, 0.56, 0.12), (0.56, 0.56, 0.22)))
            for x in (-0.38, 0.0, 0.38):
                box(mat, (0.24, 0.9, 0.24), (x, 0, top + 0.1), bevel=0.03)
        elif kind == "knight":
            top = lathe(mat, (0, 0, 0), foot)
            slab(mat, (0.06, 0, top - 0.02), KNIGHT, 0.46, 0.09)
            ball(deep, 0.075, (-0.16, -0.24, top + 1.18))
        elif kind == "bishop":
            top = lathe(mat, (0, 0, 0), (*foot, (0.42, 0.2, 0.72), (0.4, 0.4, 0.09)))
            ball(mat, 0.37, (0, 0, top + 0.36), squash=(1, 1, 1.32))
            ball(mat, 0.11, (0, 0, top + 0.92))
            box(deep, (0.07, 0.1, 0.42), (0.1, -0.33, top + 0.46), bevel=0.02).rotation_euler = (0.1, 0.55, 0)
        elif kind == "queen":
            top = lathe(mat, (0, 0, 0), (*foot, (0.44, 0.22, 0.95), (0.42, 0.42, 0.09), (0.26, 0.5, 0.42)))
            for a in range(8):
                ball(mat, 0.12, (0.46 * math.cos(a * math.pi / 4), 0.46 * math.sin(a * math.pi / 4), top + 0.05))
            ball(deep, 0.2, (0, 0, top + 0.14))
        else:
            top = lathe(mat, (0, 0, 0), (*foot, (0.46, 0.24, 1.05), (0.44, 0.44, 0.09), (0.3, 0.46, 0.4)))
            box(deep, (0.14, 0.14, 0.52), (0, 0, top + 0.24), bevel=0.03)
            box(deep, (0.4, 0.14, 0.14), (0, 0, top + 0.28), bevel=0.03)

    def make():
        scene = new_scene(size=256)
        build()
        light_and_camera(scene, target=(0, 0, 1.05), distance=9.0, height=1.9, side=-0.6, lens=80)
        render(scene, f"piece_{kind}_{'white' if white else 'black'}")
    return make


PROPS = {
    "chest": prop("chest", chest, target=(0, 0, 1.15), distance=9.5, height=3.6), "trophy": prop("trophy", trophy, target=(0, 0, 1.6), distance=10.0), "rocket": prop("rocket", rocket, target=(0, 0, 1.6), distance=11.0),
    "mix": prop("mix", mix, side=-0.9), "bell": prop("bell", ringing, target=(0, 0, 1.15), side=-1.0), "medal": prop("medal", dangling, target=(0, 0, 1.2), side=-1.0),
}

LATER = [networks, line, boundary, flowers, clusters, squeeze, letters, meanings, mood, attention, maze, gan, diffusion, tree, tokens, nextword, rag, agent, chess, lab]
MAKERS = {**PROPS, "basics": basics, "hanoi": hanoi, "river": river, "digits": digits, "icon": icon, **{make.__name__: make for make in LATER},
          **{build.__name__: small(build.__name__, build) for build in ICONS},
          **{f"piece_{kind}_{'white' if white else 'black'}": piece(kind, white) for kind in ("pawn", "knight", "bishop", "rook", "queen", "king") for white in (True, False)},
          **{f"badge_{name}": small(f"badge_{name}", build) for name, build in BADGES.items()}}
if __name__ == "__main__":
    # A moving picture is made for the props and the lessons, not for tabs, badges or the icon.
    MOVES = [n for n in MAKERS if n not in ("basics", "icon") and not n.startswith(("icon_", "badge_", "piece_"))]
    for name in WANTED or (MOVES if MOVING else MAKERS):
        for k in range(FRAMES if MOVING else 1):
            T = k / FRAMES if MOVING else None
            MAKERS[name]()
        print("DONE", name, flush=True)
