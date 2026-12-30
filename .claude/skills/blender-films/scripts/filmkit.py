"""A small kit for looping films made with Blender from a script.

    from filmkit import *            in a file of your own, see assets/example_films.py
    run({"name": (function, number_of_pictures), ...}, front=("name", ...))

    python my_films.py OUT_DIR [name ...] [--peek]                                        with `pip install bpy`
    Blender -b --factory-startup -P my_films.py -- OUT_DIR [name ...] [--peek]             with Blender itself

A film is a function that builds the scene for the moment `now.T`, from 0 to 1. Up is z, the viewer looks along y, and
about 7 units are visible from left to right. --peek renders five small pictures of each film for a first look.
"""
import math
import os
import sys

import bpy
from mathutils import Matrix

BLUE, ORANGE, PURPLE, TEAL, PINK, YELLOW, GREEN, RED = "#2f7de1", "#ef8a2b", "#8f56c4", "#35c7bd", "#e0518d", "#f2c230", "#1f9d63", "#e2513b"
WHITE, GREY, PALE, NAVY, DARK = "#f4fbfb", "#9fb3b6", "#d5dfe0", "#24356b", "#12282c"


class now:
    T = 0.0


# ---- time

def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def part(start, end):
    """How far the time is between two moments of the loop, from 0 to 1, starting and ending gently."""
    return smooth((now.T - start) / (end - start))


def bump(at, wide=0.1):
    """1 at a moment of the loop, 0 away from it."""
    return max(0, math.cos(math.pi / 2 * min(1, abs(now.T - at) / wide)))


def between(a, b, t):
    return tuple(p + (q - p) * t for p, q in zip(a, b))


def mix(a, b, t):
    """A colour between two."""
    t = min(1, max(0, t))
    return "#" + "".join(f"{round(int(a[i:i + 2], 16) * (1 - t) + int(b[i:i + 2], 16) * t):02x}" for i in (1, 3, 5))


# ---- things

def paint(shade, rough=0.35):
    linear = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    m = bpy.data.materials.new("paint")
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*(linear(int(shade[i:i + 2], 16) / 255) for i in (1, 3, 5)), 1)
    shader.inputs["Roughness"].default_value = rough
    return m


def _finish(obj, shade, bevel=0.0, soft=True, rough=0.35):
    obj.data.materials.append(paint(shade, rough))
    if bevel:
        mod = obj.modifiers.new("soft edges", "BEVEL")
        mod.width, mod.segments = bevel, 4
    for polygon in obj.data.polygons:
        polygon.use_smooth = soft
    return obj


def box(shade, size, at, bevel=0.04, rough=0.45):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    bpy.context.object.scale = size
    return _finish(bpy.context.object, shade, bevel, False, rough)


def ball(shade, radius, at, squash=(1, 1, 1), rough=0.25):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=at, segments=48, ring_count=24)
    bpy.context.object.scale = squash
    return _finish(bpy.context.object, shade, rough=rough)


def cylinder(shade, radius, depth, at, bevel=0.03, facing=False):
    """A disc or a pillar. `facing` turns its flat side to the viewer."""
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=at, vertices=64, rotation=(math.pi / 2 if facing else 0, 0, 0))
    return _finish(bpy.context.object, shade, bevel)


def cone(shade, low, high, tall, at, bevel=0.02):
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=low, radius2=high, depth=tall, location=at)
    return _finish(bpy.context.object, shade, bevel)


def tube(shade, points, thickness=0.04):
    """A round tube through the given points: lines, graphs, wires, handles."""
    data = bpy.data.curves.new("tube", "CURVE")
    data.dimensions, data.bevel_depth, data.bevel_resolution, data.use_fill_caps = "3D", thickness, 6, True
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, at in zip(spline.points, points):
        point.co = (*at, 1)
    obj = bpy.data.objects.new("tube", data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(paint(shade))
    return obj


def words(shade, text, at, size=0.6):
    """Raised lettering that faces the viewer."""
    bpy.ops.object.text_add(location=at, rotation=(math.pi / 2, 0, 0))
    obj = bpy.context.object
    obj.data.body, obj.data.size, obj.data.extrude, obj.data.align_x, obj.data.align_y = text, size, 0.03, "CENTER", "CENTER"
    obj.data.materials.append(paint(shade, 0.5))
    return obj


def block(shade, text, at, width=1.1, size=0.7, ink="#ffffff"):
    """A toy block with a word or a letter on its front."""
    box(shade, (width, 1.1, 1.1), at, 0.12)
    if text:
        words(ink, text, (at[0], at[1] - 0.57, at[2]), size)


def check(at, size=1.0):
    x, y, z = at
    tube(GREEN, [(x - 0.7 * size, y, z), (x - 0.15 * size, y, z - 0.55 * size), (x + 0.85 * size, y, z + 0.7 * size)], 0.2 * size)


def cross(at, size=1.0):
    x, y, z = at
    for side in (-1, 1):
        tube(RED, [(x - 0.65 * size, y + 0.01 * side, z - 0.65 * size * side), (x + 0.65 * size, y + 0.01 * side, z + 0.65 * size * side)], 0.18 * size)


def placed(build, x=0, y=0, z=0, size=1, turn=0):
    """Builds something around the origin, then sizes it, turns it (degrees, facing the viewer) and puts it in its place."""
    before = set(bpy.data.objects)
    build()
    fresh = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    matrix = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(turn), 4, "Y") @ Matrix.Scale(size, 4)
    for obj in fresh:
        obj.matrix_world = matrix @ obj.matrix_world


# ---- pictures

def _scene(side, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = "CYCLES", samples, True
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = side
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
    scene.view_settings.view_transform = "Standard"
    world = scene.world = bpy.data.worlds.new("soft light")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.95, 1.0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.55
    return scene


def _light_and_camera(scene, target, distance, height, side, lens):
    bpy.ops.object.empty_add(location=target)
    aim = bpy.context.object

    def look(obj):
        track = obj.constraints.new("TRACK_TO")
        track.target, track.track_axis, track.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    bpy.ops.object.camera_add(location=(side, -distance, height))
    scene.camera = bpy.context.object
    scene.camera.data.lens = lens
    look(scene.camera)
    for at, power, size in (((-4, -5, 7), 900, 6), ((6, -2, 4), 300, 5), ((0, 6, 5), 250, 6)):
        bpy.ops.object.light_add(type="AREA", location=at)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size = power, size
        look(lamp)


def run(films, front=()):
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    peek, names = "--peek" in args, [a for a in args if a != "--peek"]
    out = os.path.abspath(names.pop(0) if names else "out")
    os.makedirs(out, exist_ok=True)
    for name in names or list(films):
        build, count = films[name]
        count = 5 if peek else count
        for k in range(count):
            now.T = k / count + (0.06 if peek else 0)
            scene = _scene(260 if peek else 560, 14 if peek else 16)
            build()
            flat = name in front
            _light_and_camera(scene, (0, 0, 1.45), 12.0, 2.6 if flat else 3.4, -0.9 if flat else -2.4, 58)
            scene.render.filepath = os.path.join(out, f"{name}-{k:02d}.png")
            bpy.ops.render.render(write_still=True)
        print("DONE", name, flush=True)
