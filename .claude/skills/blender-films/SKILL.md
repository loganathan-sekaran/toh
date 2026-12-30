---
name: blender-films
description: Make small looping 3D animations with Blender from a Python script, headless, on a Mac or in a cloud container, and turn them into sprite sheets for an app or a web page. Use when somebody wants an animation, an animated illustration, an icon that moves or a 3D explainer, and no designer or video tool is at hand.
---

# Blender films from a script

Every film is one Python function that builds the scene for a moment `T` between 0 and 1. The scene is built anew for each
picture, so there are no keyframes, nothing to open by hand, and the script is the only source.

## Steps

1. Get Blender. In a container without it: `python3 -m venv v && v/bin/pip install bpy pillow` (about 430 MB, the Python
   version has to fit the wheel). On a Mac: `/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P FILE -- ARGS`.
2. Copy `scripts/filmkit.py` and `scripts/sheet.py`. Write the films in a file like `assets/example_films.py`.
3. Look first: `v/bin/python example_films.py OUT --peek` renders five small pictures of each film in seconds. Put them on one
   contact sheet with `sheet.py --contact` and look at it before anything is rendered large.
4. Render large, one process for each group of films side by side (as many as there are cores).
5. `sheet.py OUT DEST` crops each film to what is ever drawn, puts its pictures in rows of 6, and writes `NAME.webp` and
   `films.json` with shape and number of pictures. 48 pictures at 320 px take about 250 KB.
6. Play it: show one cell of the sheet at a time, about 105 ms each. `assets/play.html` shows how in 20 lines.

## What makes a film good

- One idea, readable without words in two seconds. If it needs a sentence, it is two films.
- It ends as it began, so that it can go round. Let things shrink away between 0.93 and 1 rather than vanish.
- The sentence it goes with is spoken in about 3 to 5 seconds. What matters must be seen before half of the loop.
- `part(a, b)` for a move between two moments, `bump(at)` for a short emphasis. Never move two things at once that both matter.
- Seen from the front (`side` near -0.9) for anything flat, such as graphs, cards and words. From the side for solid things.
- Leave a margin: whatever slides out must shrink or fade before the edge, or the crop shows a hard cut.
- Seven or eight soft colours for all films, one meaning for each (green is right, red is a mistake).
- Check it on a light and on a dark page. Navy lines disappear on dark ones, grey ones work on both.
- People: vary them, and never let the same kind of person be the stranger, the forger or the one who is wrong.

## Pitfalls that cost time

- A name for a front view that is missing from the list of front views gives a slanted graph.
- Two boxes in exactly the same place flicker. Give them slightly different depths.
- A radius or size of exactly 0 fails. Add 0.001, or do not build the thing.
- Something that turns must turn by a whole number of its own symmetries in one loop.
