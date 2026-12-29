"""The sounds of the app, made from scratch: soft wooden bars, small bells and a little air.

    python3 scripts/make_sounds.py [NAME ...]      (run from app/, needs numpy and ffmpeg)

Writes assets/sounds/*.mp3. All notes come from one scale, so that sounds that meet still fit.
When each one is played is written in sounds.js.
"""
import os
import subprocess
import sys

import numpy as np

RATE = 44100
OUT = "assets/sounds"
rng = np.random.default_rng(7)
NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def hz(name):
    return 440 * 2 ** ((NOTE[name[0]] + 12 * (int(name[1]) + 1) - 69) / 12)


def at(seconds):
    return np.arange(int(RATE * seconds)) / RATE


def bar(note, long=0.5, soft=1.0):
    """A wooden bar, like a marimba: warm, with a short knock at the start."""
    t, f = at(long), hz(note)
    body = np.sin(2 * np.pi * f * t) * np.exp(-t * 7 / long) + 0.22 * np.sin(2 * np.pi * 3.93 * f * t) * np.exp(-t * 28) + 0.06 * np.sin(2 * np.pi * 9.2 * f * t) * np.exp(-t * 60)
    return soft * body * np.minimum(1, t / 0.003)


def bell(note, long=1.0, soft=1.0):
    t, f = at(long), hz(note)
    parts = ((1, 1.0, 5), (2.0, 0.35, 7), (3.01, 0.16, 10), (4.2, 0.07, 14))
    return soft * sum(a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * d / long) for k, a, d in parts) * np.minimum(1, t / 0.004)


def pad(notes, long, soft=1.0):
    """A quiet chord that swells and fades."""
    t = at(long)
    shape = np.minimum(1, t / (0.25 * long)) * np.minimum(1, (long - t) / (0.5 * long))
    return soft * shape * sum(np.sin(2 * np.pi * hz(n) * t * k + p) / k ** 2 for n in notes for k, p in ((1, 0), (1.004, 1), (2, 2))) / len(notes)


def air(long, low, high, soft=1.0, rise=0.4):
    """A breath of noise whose pitch moves from `low` to `high`, as a page makes."""
    n = int(RATE * long)
    noise, out, y1, y2 = rng.standard_normal(n), np.zeros(n), 0.0, 0.0
    for i in range(n):
        f = low + (high - low) * i / n
        w = 2 * np.pi * f / RATE
        r = 1 - w / 2.2
        y = noise[i] * (1 - r) + 2 * r * np.cos(w) * y1 - r * r * y2
        out[i], y2, y1 = y, y1, y
    x = np.arange(n) / n
    shape = np.where(x < rise, np.sin(np.pi * x / rise / 2) ** 2, np.cos(np.pi * (x - rise) / (1 - rise) / 2) ** 2)
    out *= shape
    return soft * out / (np.max(np.abs(out)) + 1e-9)


def knock(f=420, soft=1.0):
    t = at(0.12)
    return soft * (np.sin(2 * np.pi * f * t * (1 - 0.6 * t)) * np.exp(-t * 55) + 0.5 * rng.standard_normal(len(t)) * np.exp(-t * 260))


def put(*parts):
    """Sounds, each with the second at which it begins, in one piece."""
    n = max(int(RATE * s) + len(x) for s, x in parts)
    out = np.zeros(n)
    for s, x in parts:
        i = int(RATE * s)
        out[i:i + len(x)] += x
    return out


def room(x, wet=0.2, long=0.5):
    """A small room around the sound."""
    out = np.concatenate([x, np.zeros(int(RATE * long))])
    for k, delay in enumerate((0.029, 0.041, 0.053, 0.071, 0.097, 0.131)):
        i = int(RATE * delay)
        out[i:i + len(x)] += wet * 0.75 ** k * x
    return out


def tune(notes, step, play=bar, long=0.5, first=0.0):
    return [(first + step * k, play(n, long)) for k, n in enumerate(notes)]


SOUNDS = {   # the sound, and its peak
    # the opening: the letters land on these notes, then a chord and a sparkle
    "start": (lambda: room(put(*tune(["C4", "E4", "G4", "C5", "E5", "G5"], 0.13, long=0.7, first=0.35), (1.15, bar("C5", 0.9)), (1.15, bar("E5", 0.9, 0.7)), (0.1, pad(["C3", "G3", "E4"], 3.0, 0.28)), *tune(["G5", "C6", "E6"], 0.09, lambda n, l: bell(n, l, 0.35), 1.0, 1.45)), 0.22), 0.8),
    # going somewhere and coming back
    "open": (lambda: put((0, air(0.26, 500, 2200, 0.35)), (0.05, bar("G4", 0.3, 0.8)), (0.13, bar("C5", 0.35))), 0.5),
    "back": (lambda: put((0, air(0.24, 2000, 500, 0.3)), (0.04, bar("C5", 0.3, 0.8)), (0.12, bar("G4", 0.35))), 0.45),
    # into a lesson or a lab, from one tab to another, the next question, the missed ones once more, what comes next
    "dive": (lambda: put((0, air(0.38, 260, 2600, 0.5, 0.7)), (0.06, bar("C4", 0.3, 0.7)), (0.15, bar("G4", 0.3, 0.7)), (0.25, bell("C5", 0.5, 0.6))), 0.5),
    "slide": (lambda: put((0, air(0.17, 900, 2300, 0.4, 0.5)), (0.04, bar("E5", 0.16, 0.7))), 0.35),
    "turn": (lambda: put((0, air(0.2, 1500, 4000, 0.7, 0.6)), (0.13, air(0.08, 3800, 2400, 0.35))), 0.28),
    "retry": (lambda: put((0, air(0.3, 2800, 500, 0.45, 0.3)), (0.02, bar("E5", 0.2, 0.6)), (0.11, bar("C5", 0.2, 0.6)), (0.24, bar("G5", 0.4, 0.8))), 0.45),
    "rise": (lambda: put((0, air(0.3, 500, 1900, 0.35, 0.6)), (0.05, bar("G4", 0.25, 0.6)), (0.14, bar("D5", 0.3, 0.6))), 0.4),
    "pick": (lambda: put((0, knock(700, 0.5)), (0.0, bar("A4", 0.12, 0.6))), 0.35),
    "next": (lambda: put((0, air(0.3, 900, 3200, 0.7, 0.55)), (0.16, bar("D5", 0.22, 0.35))), 0.35),
    "save": (lambda: put((0, air(0.09, 3500, 4500, 0.6)), (0.1, air(0.12, 4200, 3300, 0.7)), (0.26, bell("G5", 0.5, 0.8))), 0.4),
    # answers: a wrong one is kind, not a buzzer
    "right": (lambda: room(put(*tune(["C5", "E5", "G5"], 0.08, lambda n, l: bell(n, l), 0.6)), 0.12, 0.25), 0.6),
    "wrong": (lambda: put((0, bar("E4", 0.4, 0.9)), (0.16, bar("D4", 0.5, 0.9))), 0.5),
    # the end of a quiz
    "pass": (lambda: room(put(*tune(["G4", "C5", "E5"], 0.13, long=0.5), (0.42, bar("G5", 1.0)), (0.42, bar("C5", 1.0, 0.7)), (0.42, pad(["C4", "E4", "G4"], 1.3, 0.3)), *tune(["C6", "E6"], 0.1, lambda n, l: bell(n, l, 0.4), 0.9, 0.62))), 0.7),
    "perfect": (lambda: room(put(*tune(["C5", "E5", "G5", "C5", "E5", "G5"], 0.1, long=0.45), (0.62, bar("F5", 0.4)), (0.62, bar("A4", 0.4, 0.7)), (0.86, bar("G5", 0.4)), (0.86, bar("B4", 0.4, 0.7)), (1.12, bell("C6", 1.5, 0.9)), (1.12, bar("E5", 1.2)), (1.12, pad(["C4", "G4", "E5"], 1.7, 0.35)), *tune(["E6", "G6", "C7"], 0.09, lambda n, l: bell(n, l, 0.3), 0.9, 1.4)), 0.22), 0.75),
    "again": (lambda: room(put((0, bar("C5", 0.5, 0.8)), (0.18, bar("A4", 0.5, 0.8)), (0.4, bar("G4", 0.5, 0.8)), (0.64, bar("C5", 0.7))), 0.12, 0.2), 0.5),
    # a badge, a goal, a rank, a streak
    "reward": (lambda: room(put(*tune(["E5", "G5", "C6", "E6"], 0.07, lambda n, l: bell(n, l, 0.8), 0.9), (0.3, bell("G6", 1.1, 0.5)))), 0.6),
    # a model starts to train, and has finished
    "go": (lambda: put((0, bar("C4", 0.25)), (0.09, bar("G4", 0.25)), (0.18, bar("C5", 0.35)), (0, air(0.35, 300, 1500, 0.25))), 0.5),
    "done": (lambda: room(put((0, bell("G5", 0.5, 0.9)), (0.14, bell("E5", 0.5, 0.9)), (0.28, bell("C6", 0.9))), 0.15, 0.3), 0.55),
    # chess pieces on wood
    "move": (lambda: knock(330), 0.5),
    "take": (lambda: put((0, knock(520, 0.8)), (0.07, knock(250))), 0.6),
}

os.makedirs(OUT, exist_ok=True)
for name, (make, peak) in SOUNDS.items():
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    x = make()
    fade = int(RATE * 0.02)
    x[-fade:] *= np.linspace(1, 0, fade)
    x = x * peak / np.max(np.abs(x))
    raw = (x * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-", "-map_metadata", "-1", "-b:a", "80k", f"{OUT}/{name}.mp3"], input=raw, check=True)
    print(f"{name:8} {len(x) / RATE:.2f} s, loudness {20 * np.log10(np.sqrt(np.mean(x ** 2))):.0f} dB, {os.path.getsize(f'{OUT}/{name}.mp3') // 1024} KB")
