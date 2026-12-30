// Runs a lesson's model: plays its corrections, keeps the scores along the way, and lists
// earlier runs. `lesson.create(settings, seed)` gives something with step(), scores(),
// steps, and optionally `finished`, `extra` data or methods that its picture uses.
import { useCallback, useEffect, useRef, useState } from 'react';
import { leave, midway, walk } from './core/walk';

export const SPEEDS = [1, 3, 10, 40, 150];
export const SPEED_NAMES = ['Very slow', 'Slow', 'Steady', 'Fast', 'Very fast'];

// A model that can `walk` shows a single correction part by part. `slow` says that the screen has a picture for
// that, and `see` how it is described (core/atwork.js), when the model does not walk by itself. Then the first corrections go part by part, and after them only those at the lowest speed, or by hand.
// The very first one, and the lowest speed where that is a choice, leave time to read what is said about each part.
export const PART = 1700, READ = 4500, FIRST_SLOW = 2;

export function useSim(lesson, active, slow = false, see = null) {
  const [, redraw] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(lesson.speed === undefined ? 2 : lesson.speed);
  const [runs, setRuns] = useState([]);
  const box = useRef(null);
  const show = useCallback(() => redraw((n) => n + 1), []);

  const mark = () => {
    const b = box.current, last = b.marks[b.marks.length - 1];
    if (last && last.step === b.sim.steps) return;
    b.marks.push({ step: b.sim.steps, ...b.sim.scores() });
    if (b.marks.length > 160) b.marks = b.marks.filter((m, i) => i === 0 || i >= 100 || i % 2 === 0); // thin out the oldest
  };
  const begin = (settings, seed) => {
    box.current = { settings, seed, sim: lesson.create(settings, seed), marks: [], target: lesson.steps, can: false, runId: (box.current ? box.current.runId : 0) + 1 };
    const { sim } = box.current;
    if (slow && see && see(sim)) { box.current.can = true; sim.part = null; sim.round = null; }
    mark();
  };
  if (!box.current) begin(lesson.defaults, 1);

  const stepOnce = () => {
    const b = box.current;
    if (b.can && leave(b.sim, see)) return; // the rest of a correction that was begun
    if (b.sim.finished) return;
    b.sim.step();
    if (b.sim.steps % (lesson.markEvery || 1) === 0 || b.sim.finished) mark();
  };

  // One part of a correction. The model says when the correction is done.
  const walkOnce = () => { const b = box.current; b.sim.slow = true; if (b.can ? walk(b.sim, see) : b.sim.walk()) mark(); };
  const inParts = () => slow && (box.current.can || !!box.current.sim.inParts);

  // Start again. The run so far joins the list if it got anywhere.
  const start = useCallback((settings, seed) => {
    const b = box.current;
    if (b.sim.steps > 0) { mark(); setRuns((r) => [...r, { settings: b.settings, step: b.sim.steps, scores: b.marks[b.marks.length - 1] }].slice(-12)); }
    begin(settings, seed === undefined ? b.seed : seed);
    setPlaying(false);
    show();
  }, []);

  useEffect(() => { if (!active) setPlaying(false); }, [active]);
  useEffect(() => {
    if (!playing) return undefined;
    const b = box.current;
    if (b.sim.steps >= b.target) b.target += lesson.steps; // Play after the end means: keep going
    const perSecond = SPEEDS[speed], frames = Math.min(perSecond, 8);
    let owed = 0, timer = null;
    const bySlow = () => inParts() && !(b.sim.finished && !midway(b.sim)) && (speed === 0 || b.sim.steps < FIRST_SLOW || (b.can && midway(b.sim) && b.sim.slow));
    const turn = () => {
      if (bySlow()) { const rest = (speed === 0 && lesson.speed !== 0) || (b.sim.steps === 0 || (b.can && see.early && b.sim.steps === 1)) ? READ : PART; walkOnce(); show(); timer = setTimeout(turn, rest); return; }
      b.sim.slow = false;
      owed += perSecond / frames;
      const began = Date.now();
      while (owed >= 1 && b.sim.steps < b.target && !b.sim.finished) {
        stepOnce(); owed--;
        if (Date.now() - began > 90) owed = 0; // a slow device does fewer, and stays responsive
      }
      if (b.sim.finished || b.sim.steps >= b.target) { mark(); setPlaying(false); show(); return; }
      show();
      // A step can take longer than the time between two turns: a game of chess on a slow phone does. Then it
      // rests for as long as it worked, so that a tap on a tab or on Pause is heard in between.
      const took = Date.now() - began;
      timer = setTimeout(turn, Math.max(1000 / frames - took, took));
    };
    timer = setTimeout(turn, bySlow() ? 150 : 1000 / frames);
    return () => clearTimeout(timer);
  }, [playing, speed, box.current.runId]);

  const b = box.current;
  return {
    sim: b.sim, marks: b.marks, settings: b.settings, seed: b.seed, runId: b.runId, runs, playing, speed, done: (!!b.sim.finished && !(b.can && midway(b.sim))) || b.sim.steps >= b.target,
    setPlaying, setSpeed, start, show, parts: inParts(),
    step: () => { setPlaying(false); if (inParts()) walkOnce(); else stepOnce(); show(); },
  };
}
