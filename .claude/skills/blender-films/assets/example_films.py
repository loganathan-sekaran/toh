"""Two films to begin with. Run: python example_films.py OUT --peek"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from filmkit import *  # noqa: E402,F403


def curve(t):
    return 0.35 + 2.2 * math.exp(-4.2 * t) + 2.9 * max(0, t - 0.42) ** 1.6


def best_moment():
    """A line falls and rises again. At its lowest point a flag is put up."""
    seen, thin = min(1, now.T / 0.72), 1 - part(0.93, 1)
    tube(GREY, [(-2.8, 0, 2.9), (-2.8, 0, 0), (2.9, 0, 0)], 0.06)
    points = [(-2.6 + 5.2 * k / 60, -0.1, curve(k / 60)) for k in range(max(2, round(60 * seen)) + 1)]
    tube(ORANGE, points, 0.075 * thin + 0.001)
    up = part(0.4, 0.52) * thin
    if up > 0.02:
        x, z = -2.6 + 5.2 * 0.51, curve(0.51)
        ball(GREEN, 0.23 * up, (x, -0.2, z))
        tube(GREEN, [(x, -0.2, z), (x, -0.2, z + 1.6 * up)], 0.05)
        box(GREEN, (0.9 * up, 0.08, 0.5 * up), (x + 0.45 * up, -0.2, z + 1.35 * up), 0.02)


def two_words():
    """Two words change places on their way into another language."""
    end = 1 - part(0.93, 1)
    for text, a, b, shade, late in (("red", -1.1, 1.2, RED, 0.0), ("boat", 1.1, -1.2, TEAL, 0.2)):
        placed(lambda: block(shade, text, (0, 0, 0.6), 2.2), a, 0, 2.0, 0.75)
        g = part(0.12 + late, 0.32 + late) * end
        if g > 0.02:
            tube(shade, [(a, 0.1, 1.95), between((a, 0.1, 1.95), (b, 0.1, 0.9), g)], 0.055)
        h = part(0.3 + late, 0.42 + late) * end
        if h > 0.03:
            placed(lambda: block(shade, {"red": "rojo", "boat": "barco"}[text], (0, 0, 0.6), 2.5), b, 0, 0, 0.75 * h)


run({"best_moment": (best_moment, 48), "two_words": (two_words, 48)}, front=("best_moment", "two_words"))
