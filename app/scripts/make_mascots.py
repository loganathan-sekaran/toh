"""The mascots of AI Tutor, for the app icon and inside the app. Headless Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P make_mascots.py -- OUT_DIR [name ...]

(or `python make_mascots.py -- OUT_DIR` where the bpy package is installed)

Writes one transparent 1024 px PNG per name: tutor graduate idea book (the robot),
owl owl-graduate, and spark.
The coloured background is added afterwards, so the same render can be tried on any colour.
"""
import math
import os
import sys

import bpy
from mathutils import Matrix

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(args[0]) if args else os.path.abspath("icons")
WANTED = args[1:] or ["tutor", "graduate", "idea", "book", "owl", "owl-graduate", "spark"]
os.makedirs(OUT, exist_ok=True)


def colour(hex_code):
    r, g, b = (int(hex_code[i:i + 2], 16) / 255 for i in (1, 3, 5))
    to_linear = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (to_linear(r), to_linear(g), to_linear(b), 1)


def material(name, hex_code, rough=0.18, glow=0.0, coat=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = colour(hex_code)
    shader.inputs["Roughness"].default_value = rough
    for part, value in (("Coat Weight", coat), ("Coat Roughness", 0.08)):  # the glossy top layer
        if part in shader.inputs:
            shader.inputs[part].default_value = value
    if glow and "Emission Color" in shader.inputs:
        shader.inputs["Emission Color"].default_value = colour(hex_code)
        shader.inputs["Emission Strength"].default_value = glow
    return m


def smooth(obj, mat, bevel=0.0, rounds=0):
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("soft edges", "BEVEL")
        mod.width, mod.segments = bevel, 6
    if rounds:
        obj.modifiers.new("round", "SUBSURF").levels = rounds
        obj.modifiers["round"].render_levels = rounds
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    return obj


def box(mat, size, at, bevel=0.05, rounds=0, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at, rotation=rotation)
    obj = bpy.context.object
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return smooth(obj, mat, bevel, rounds)


def cylinder(mat, radius, depth, at, rotation=(0, 0, 0), bevel=0.02):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=at, vertices=64, rotation=rotation)
    return smooth(bpy.context.object, mat, bevel)


def ball(mat, radius, at, squash=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=at, segments=64, ring_count=32)
    obj = bpy.context.object
    obj.scale = squash
    return smooth(obj, mat)


def tube(mat, points, thickness):
    """A round tube through the given points."""
    data = bpy.data.curves.new("tube", "CURVE")
    data.dimensions = "3D"
    data.bevel_depth, data.bevel_resolution, data.use_fill_caps = thickness, 8, True
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, at in zip(spline.points, points):
        point.co = (*at, 1)
    obj = bpy.data.objects.new("tube", data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def mascot(antenna=True):
    """The tutor: a round-headed robot with a screen face, big eyes and a smile."""
    body = material("body", "#35c7bd")
    face = material("face", "#f4fbfb", 0.12)
    dark = material("dark", "#10262a", 0.1)
    warm = material("warm", "#ffc93c")
    box(body, (2.05, 1.6, 1.7), (0, 0, 1.5), bevel=0.55, rounds=2)                       # head
    box(face, (1.55, 0.16, 1.05), (0, -0.78, 1.5), bevel=0.3, rounds=1)                   # screen
    for x in (-0.38, 0.38):
        ball(dark, 0.17, (x, -0.87, 1.62), squash=(1, 0.45, 1.2))                         # eyes
        ball(material("glint", "#ffffff", 0.05, glow=1.5), 0.05, (x + 0.06, -0.95, 1.71)) # the light in them
    smile = [(0.3 * math.sin(a), -0.875, 1.36 - 0.13 * math.cos(a)) for a in (i * math.pi / 18 - math.pi / 2.4 for i in range(16))]
    tube(dark, smile, 0.035)
    for x in (-0.5, 0.5):
        ball(material("cheek", "#ff8fa3", 0.4), 0.1, (x, -0.86, 1.33), squash=(1, 0.3, 0.7))
    box(body, (1.3, 1.05, 0.6), (0, 0, 0.36), bevel=0.25, rounds=1)                       # shoulders
    for x in (-1.14, 1.14):
        cylinder(warm, 0.22, 0.2, (x, 0, 1.5), rotation=(0, math.pi / 2, 0), bevel=0.06)   # ears
    if antenna:
        cylinder(body, 0.05, 0.42, (0, 0, 2.5))
        ball(warm, 0.17, (0, 0, 2.8))


def owl(tufts=True):
    """A second mascot: a round owl in glasses. Owls stand for wisdom and study."""
    feather = material("feather", "#7a5cc7")
    belly = material("belly", "#f2e9ff", 0.3)
    dark = material("dark", "#1b1033", 0.1)
    gold = material("gold", "#ffc93c")
    ball(feather, 1.15, (0, 0, 1.35), squash=(1, 0.85, 1.12))                         # body
    ball(belly, 0.78, (0, -0.52, 1.05), squash=(1, 0.5, 1.05))                        # belly
    for x in (-0.62, 0.62) if tufts else ():                                          # ear tufts
        bpy.ops.mesh.primitive_cone_add(radius1=0.3, depth=0.6, location=(x, 0, 2.55), rotation=(0, math.radians(x * -28), 0))
        smooth(bpy.context.object, feather)
    for x in (-0.44, 0.44):
        ball(material("eye white", "#ffffff", 0.1), 0.38, (x, -0.8, 1.72), squash=(1, 0.45, 1))
        ball(dark, 0.19, (x, -0.97, 1.72), squash=(1, 0.4, 1))
        ball(material("glint", "#ffffff", 0.05, glow=1.5), 0.06, (x + 0.07, -1.05, 1.8))
        ring = [(x + 0.42 * math.cos(a), -0.98, 1.72 + 0.42 * math.sin(a)) for a in (i * math.pi / 16 for i in range(33))]
        tube(gold, ring, 0.035)                                                       # glasses
    tube(gold, [(-0.03, -0.98, 1.74), (0.03, -0.98, 1.74)], 0.03)
    bpy.ops.mesh.primitive_cone_add(radius1=0.14, depth=0.3, location=(0, -1.0, 1.42), rotation=(math.radians(100), 0, 0))
    smooth(bpy.context.object, material("beak", "#ff9f1c"))
    for x in (-0.95, 0.95):                                                           # wings
        ball(material("wing", "#5b3fa8"), 0.5, (x, -0.05, 1.15), squash=(0.45, 0.7, 1.25))
    for x in (-0.35, 0.35):
        ball(material("foot", "#ff9f1c"), 0.2, (x, -0.45, 0.15), squash=(1, 1.3, 0.5))


def spark():
    """A third mascot: one glowing node of a neural network, with a face and two small helpers."""
    core = material("core", "#ffc93c", 0.08, glow=0.5)
    dark = material("dark", "#2a1a00", 0.1)
    wire = material("wire", "#f4fbfb", 0.2, glow=0.4)
    ball(core, 1.0, (0, 0, 1.5))
    for x in (-0.34, 0.34):
        ball(dark, 0.15, (x, -0.9, 1.66), squash=(1, 0.5, 1.25))
        ball(material("glint", "#ffffff", 0.05, glow=1.5), 0.05, (x + 0.05, -0.99, 1.75))
    smile = [(0.3 * math.sin(a), -0.93, 1.38 - 0.14 * math.cos(a)) for a in (i * math.pi / 18 - math.pi / 2.4 for i in range(16))]
    tube(dark, smile, 0.035)
    for x in (-0.52, 0.52):
        ball(material("cheek", "#ff8a5c", 0.4), 0.11, (x, -0.84, 1.36), squash=(1, 0.3, 0.7))
    # the nodes it is connected to: what makes it part of a network
    for (x, z), shade in (((-1.75, 2.55), "#35c7bd"), ((1.75, 2.55), "#ff6b8b"), ((-1.8, 0.55), "#7a5cc7"), ((1.8, 0.55), "#35c7bd")):
        tube(wire, [(0.72 * x / abs(x) * 0.95, 0, 1.5 + (z - 1.5) * 0.4), (x, 0, z)], 0.05)
        ball(material("small node", shade, 0.1, glow=0.3), 0.3, (x, 0, z))


def tip(objects, pivot, degrees):
    """Tip a group towards the viewer about a point, so the top of a flat thing can be seen."""
    turn = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(degrees), 4, "X") @ Matrix.Translation([-v for v in pivot])
    for obj in objects:
        obj.matrix_world = turn @ obj.matrix_world


def extras(name):
    before = set(bpy.data.objects)
    if name == "graduate":   # a mortarboard: the tutor has finished school
        cap = material("cap", "#24356b", 0.75, coat=0)        # cloth, or the lights bleach its top
        box(cap, (1.25, 1.25, 0.34), (0, 0, 2.42), bevel=0.12, rounds=1)
        box(cap, (1.75, 1.75, 0.1), (0, 0, 2.66), bevel=0.03, rotation=(0, 0, math.pi / 4))
        gold = material("tassel", "#ffc93c")
        ball(gold, 0.09, (0, 0, 2.74))
        tube(gold, [(0, 0, 2.74), (0.62, -0.62, 2.72), (0.78, -0.78, 2.2)], 0.025)
        ball(gold, 0.09, (0.78, -0.78, 2.12), squash=(1, 1, 1.6))
        bpy.context.view_layer.update()
        tip([o for o in bpy.data.objects if o not in before], (0, 0, 2.35), 17)
    elif name == "idea":     # a glowing bulb where the antenna is: the moment of understanding
        cylinder(material("neck", "#5c6b70", 0.3), 0.14, 0.22, (0, 0, 2.46))
        ball(material("bulb", "#ffd23f", 0.05, glow=0.9), 0.36, (0, 0, 2.9), squash=(1, 1, 1.12))
        ray = material("ray", "#ffd23f", 0.2, glow=0.8)
        for k in range(5):
            a = math.pi * (0.1 + 0.2 * k)
            tube(ray, [(0.58 * math.cos(a), 0, 2.9 + 0.58 * math.sin(a)), (0.82 * math.cos(a), 0, 2.9 + 0.82 * math.sin(a))], 0.045)
    elif name == "network": # a small neural network over its head: what it teaches
        node = material("node", "#ffc93c", 0.1, glow=1.2)
        wire = material("wire", "#f4fbfb", 0.2, glow=0.6)
        layers = [[(-1.1, 2.55), (-1.1, 3.25)], [(0, 2.75), (0, 3.45), (0, 2.6 + 1.5)], [(1.1, 2.9)]]
        layers[1] = [(0, 2.5), (0, 3.05), (0, 3.6)]
        for left, right in zip(layers, layers[1:]):
            for a in left:
                for b in right:
                    tube(wire, [(a[0], 0, a[1]), (b[0], 0, b[1])], 0.018)
        for layer in layers:
            for x, z in layer:
                ball(node, 0.17, (x, 0, z))
    elif name == "book":     # an open book in front: a place to learn
        cover = material("cover", "#ff6b4a", 0.2)
        page = material("page", "#fffaf0", 0.35)
        for side in (-1, 1):
            box(cover, (1.25, 0.1, 0.95), (side * 0.62, -1.22, 0.55), bevel=0.04, rotation=(math.radians(-58), 0, math.radians(side * -9)))
            box(page, (1.12, 0.1, 0.84), (side * 0.6, -1.26, 0.6), bevel=0.03, rotation=(math.radians(-58), 0, math.radians(side * -9)))


def render(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = 1024
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.85, 0.93, 1.0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
    scene.world = world

    if name.startswith("owl"):
        owl(tufts=name == "owl")
        if name == "owl-graduate":
            extras("graduate")
    elif name == "spark":
        spark()
    else:
        mascot(antenna=name in ("tutor", "book"))
        extras(name)

    tall = {"graduate": 1.75, "idea": 1.85, "network": 2.0, "book": 1.35, "owl": 1.45, "owl-graduate": 1.6, "spark": 1.55}.get(name, 1.6)
    bpy.ops.object.empty_add(location=(0, 0, tall))
    aim = bpy.context.object
    bpy.ops.object.camera_add(location=(-1.6, -11.5, tall + 1.2))
    camera = bpy.context.object
    camera.data.lens = 62 if name == "spark" else 70 if name in ("network", "idea", "owl-graduate") else 78
    track = camera.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = camera
    # a big soft key light, a fill, and a rim light from behind for the glossy edge
    for at, power, size in (((-4, -6, 7), 1400, 5), ((5, -5, 3), 450, 6), ((2, 6, 6), 900, 3)):
        bpy.ops.object.light_add(type="AREA", location=at)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size = power, size
        point = lamp.constraints.new("TRACK_TO")
        point.target, point.track_axis, point.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"

    scene.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("WROTE", scene.render.filepath)


for name in WANTED:
    render(name)
print("DONE", ", ".join(WANTED))
