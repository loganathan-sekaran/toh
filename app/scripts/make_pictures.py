"""Lesson pictures for AI Tutor, made headless with Blender.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P make_pictures.py -- OUT_DIR [name ...]

Writes one transparent PNG per picture into OUT_DIR. Names: basics hanoi river digits icon.
Everything is built from simple shapes by this script, so there is nothing else to load.
"""
import math
import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(args[0]) if args else os.path.abspath("out")
WANTED = args[1:] or ["basics", "hanoi", "river", "digits", "icon"]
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


def new_scene(size=640):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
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


def render(scene, name):
    scene.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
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
    cylinder(material("disc", DISCS[4], 0.4), 0.3, 0.3, (1.8, 0, 0.45), bevel=0.1)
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
    boat = material("boat", "#b5733c", 0.6)
    box(boat, (1.3, 0.62, 0.2), (0, -0.2, 0.42), bevel=0.09)
    def figure(mat, at, tall, wide):
        ball(mat, wide, (at[0], at[1], at[2] + tall * 0.42), squash=(1, 1, tall / (2 * wide) * 0.8))
        ball(mat, wide * 0.62, (at[0], at[1], at[2] + tall * 0.92))
    figure(material("farmer", "#f2c230", 0.5), (-0.28, -0.2, 0.5), 0.95, 0.24)
    figure(material("goat", "#f4d9b8", 0.6), (0.32, -0.2, 0.5), 0.6, 0.2)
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
    for dx, dy, sx, sy in ((0, 0.75, 1.6, 0.1), (0, -0.75, 1.6, 0.1), (0.75, 0, 0.1, 1.6), (-0.75, 0, 0.1, 1.6)):
        box(frame, (sx, sy, 0.1), (0.75 + dx, 1.0 + dy, 1.15), bevel=0.03)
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


MAKERS = {"basics": basics, "hanoi": hanoi, "river": river, "digits": digits, "icon": icon}
for name in WANTED:
    MAKERS[name]()
print("DONE", ", ".join(WANTED))
