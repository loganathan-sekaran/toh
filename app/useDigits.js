// Runs the digits lesson: trains the chosen model a few examples at a time, marks it on
// pictures it has never seen, and keeps snapshots so training can be looked back over.
import { useCallback, useEffect, useRef, useState } from 'react';
import data from './core/digits-data.json';
import { MODELS, accuracy, best, loadDigits, seededRandom, shift } from './core/digits';

const fromBase64 = (text) => {
  const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/', out = [];
  let bits = 0, held = 0;
  for (const ch of text) {
    const v = letters.indexOf(ch);
    if (v < 0) continue;
    held = (held << 6) | v; bits += 6;
    if (bits >= 8) { bits -= 8; out.push((held >> bits) & 255); }
  }
  return out;
};

const ALL = loadDigits(data, fromBase64);
const TRAIN = ALL.slice(0, 1200);
// Pictures no model is ever trained on, and the same pictures moved one pixel to the right.
export const UNSEEN = ALL.slice(1200, 1500);
export const MOVED = UNSEEN.map((e) => ({ x: shift(e.x, 1, 0), label: e.label }));

export const DEFAULTS = { model: 'conv', rate: 0.1, examples: 1200, moved: false };
export const BATCH = 16, MARK_EVERY = 10, LESSON_STEPS = 600;
// Corrections per second, slowest to fastest.
export const SPEEDS = [1, 2, 5, 15, 50, 200];

export function useDigits(active) {
  const [view, setView] = useState(null);
  const [runs, setRuns] = useState([]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const box = useRef({});
  Object.assign(box.current, { speed });

  const answer = (model, x) => { const out = model.forward(x); return { out, says: best(out.p) }; };

  const draw = useCallback(() => {
    const b = box.current, at = b.lookAt === null ? b.marks.length - 1 : b.lookAt;
    const shown = b.lookAt === null ? b.model : b.model.at(b.marks[at].saved);
    const example = b.example && { ...b.example, ...answer(shown, b.example.x) };
    setView({
      runId: b.runId, settings: b.settings, step: b.marks[at].step, frontier: b.step, lookingBack: b.lookAt !== null,
      marks: b.marks, at, example, model: shown, taught: b.lookAt === null ? b.taught : null,
      target: b.target, done: b.step >= b.target,
    });
  }, []);

  const mark = () => {
    const b = box.current, began = Date.now();
    b.marks.push({ step: b.step, unseen: accuracy(b.model, UNSEEN), moved: accuracy(b.model, MOVED), size: b.model.size(), saved: b.model.save() });
    // A model that is slow to mark is marked less often, so the screen keeps moving.
    b.markEvery = Date.now() - began > 40 ? 5 * MARK_EVERY : MARK_EVERY;
  };

  const record = () => {
    const b = box.current;
    if (!b.model || b.step < 50) return;
    const last = b.marks[b.marks.length - 1];
    setRuns((r) => [...r, { settings: b.settings, steps: b.step, unseen: last.unseen, moved: last.moved, size: last.size }]);
  };

  const start = useCallback((settings, seed = 1) => {
    const b = box.current;
    record();
    const random = seededRandom(seed);
    Object.assign(b, {
      settings, random, runId: (b.runId || 0) + 1, model: MODELS[settings.model].create(random), step: 0, marks: [],
      lookAt: null, taught: null, target: LESSON_STEPS, example: { ...UNSEEN[0], kind: 'unseen' },
    });
    mark();
    draw();
    setPlaying(false);
  }, [draw]);

  // One correction from a handful of examples. The first of them is put on screen,
  // with the answer the model gave before it was corrected.
  const learnOnce = () => {
    const b = box.current, { examples, moved, rate } = b.settings;
    const batch = Array.from({ length: BATCH }, () => {
      const e = TRAIN[Math.floor(b.random() * examples)];
      if (!moved) return e;
      return { x: shift(e.x, Math.floor(b.random() * 3) - 1, Math.floor(b.random() * 3) - 1), label: e.label };
    });
    b.example = { ...batch[0], kind: 'training' };
    b.taught = null;
    b.model.learn(batch, rate);
    b.step++;
    if (b.step % b.markEvery === 0) mark();
  };

  useEffect(() => { if (!active) setPlaying(false); }, [active]);
  useEffect(() => { start(DEFAULTS); }, [start]);

  useEffect(() => {
    const b = box.current;
    if (!playing) return undefined;
    b.lookAt = null;
    if (b.step >= b.target) b.target += LESSON_STEPS; // Play after the end means: keep training
    const timer = setInterval(() => {
      const perSecond = SPEEDS[b.speed], frames = Math.min(perSecond, 12);
      b.owed = (b.owed || 0) + perSecond / frames;
      while (b.owed >= 1 && b.step < b.target) { learnOnce(); b.owed--; }
      draw();
      if (b.step >= b.target) setPlaying(false);
    }, 1000 / Math.min(SPEEDS[b.speed], 12));
    return () => clearInterval(timer);
  }, [playing, speed, draw]);

  const stepOnce = () => { setPlaying(false); const b = box.current; b.lookAt = null; if (b.step >= b.target) b.target += LESSON_STEPS; learnOnce(); draw(); };
  // Look at the model as it was at an earlier mark. null = now.
  const look = (index) => { setPlaying(false); const b = box.current; b.lookAt = index >= b.marks.length - 1 ? null : index; draw(); };
  const show = (example) => { const b = box.current; b.example = example; b.taught = null; draw(); };
  const nextUnseen = () => show({ ...UNSEEN[Math.floor(Math.random() * UNSEEN.length)], kind: 'unseen' });
  const showMistake = () => {
    const b = box.current, shown = b.lookAt === null ? b.model : b.model.at(b.marks[b.lookAt].saved);
    const from = Math.floor(Math.random() * UNSEEN.length);
    for (let k = 0; k < UNSEEN.length; k++) {
      const e = UNSEEN[(from + k) % UNSEEN.length];
      if (best(shown.forward(e.x).p) !== e.label) { show({ ...e, kind: 'unseen' }); return true; }
    }
    return false;
  };
  const nudge = () => { const b = box.current; if (b.example) show({ ...b.example, x: shift(b.example.x, 1, 0), kind: 'moved' }); };
  const paint = (x) => show({ x, label: null, kind: 'drawn' });
  // One correction from the picture on screen alone, to see a single step of learning.
  const teach = () => {
    const b = box.current;
    if (!b.example || b.example.label === null) return;
    setPlaying(false);
    b.lookAt = null;
    const before = b.model.forward(b.example.x).p;
    b.model.learn([b.example], b.settings.rate);
    b.taught = { before };
    draw();
  };

  return { view, runs, playing, speed, setPlaying, setSpeed, start, stepOnce, look, nextUnseen, showMistake, nudge, paint, teach };
}
