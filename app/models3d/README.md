# The 3D models of the lessons

Every model that appears in the scenes of the lessons, as a 3D shape with its colours, for use in
other projects. The files are glTF binaries (`.glb`). Blender, three.js, Unity, Godot and most
3D viewers open them.

- 101 models of the stage: people, animals, things and signs (`cat.glb`, `laptop.glb`, `scales.glb`, ...).
  The app shows pictures of them, which are in `assets/models/`.
- Professor Pico in two poses: `pico_wave.glb` and `pico_point.glb`.
- Seven props: `chest`, `trophy`, `rocket`, `mix`, `bell`, `fire`, `medal`.

They are not drawn by hand. Python scripts build them in Blender, and the same scripts write these
files, so a change to a script changes the picture and the shape together:

```bash
cd app
blender -b --factory-startup -P scripts/make_models.py -- models3d --shapes            # all 101, or name some
blender -b --factory-startup -P scripts/make_professor.py -- models3d --shapes wave    # Pico, in any of his poses
blender -b --factory-startup -P scripts/make_pictures.py -- models3d --shapes chest    # a prop
```

A model stands on the ground at the origin, about 2 units high, with Y up. The materials are plain
colours with a roughness, so they look right in any light. The app does not load these files.
