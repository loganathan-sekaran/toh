// Runs the digits lesson: trains the chosen model a few examples at a time, marks it on
// pictures it has never seen, and keeps snapshots so training can be looked back over.
import { useCallback, useEffect, useRef, useState } from 'react';
import { ALL } from './core/digit-pictures';
import { seeDigits } from './core/atwork';
import { DIGITS } from './core/standard';
import { Rewind } from './core/rewind';
import { lastOf, midway, walk } from './core/walk';
import { FIRST_SLOW, PART, READ } from './useSim';
import { MODELS, accuracy, best, evaluate, seededRandom, shift } from './core/digits';

const TRAIN = ALL.slice(0, 1200);
// Pictures no model is ever trained on, and the same pictures moved one pixel to the right.
export const UNSEEN = ALL.slice(1200, 1500);
export const MOVED = UNSEEN.map((e) => ({ x: shift(e.x, 1, 0), label: e.label }));

export const DEFAULTS = DIGITS;
export const BATCH = 16, MARK_EVERY = 10, LESSON_STEPS = 600;
const lengthOf = (settings) => settings.steps || LESSON_STEPS;
// Corrections per second, slowest to fastest.
export const SPEEDS = [1, 2, 5, 15, 50, 200];

// `slow`: the network is shown at work, and its first corrections part by part, as in useSim.js.
export function useDigits(active, slow = false) {
  const [view, setView] = useState(null);
  const [runs, setRuns] = useState([]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const box = useRef({});
  Object.assign(box.current, { speed });

  const answer = (model, x) => { const out = model.forward(x); return { out, says: best(out.p) }; };

  const draw = useCallback(() => {
    const b = box.current, w = b.walker, atWork = !slow || !w ? null : w.round ? { view: w.round, part: w.part } : { view: w.see(), part: -1 };
    const shown = b.model, step = b.run.steps, marks = b.marks.filter((m) => m.step <= step);
    // A training picture keeps the answer the model gave before that correction.
    const example = b.example && { ...b.example, ...(b.example.asked || answer(shown, b.example.x)) };
    setView({
      runId: b.runId, atWork: atWork && atWork.view ? atWork : null, settings: b.settings, step, far: b.past.far, atStart: step === 0 && !(w && w.round),
      notice: b.notice, version: `${b.runId}-${step}-${b.teachings}`,
      marks, at: marks.length - 1, lookingBack: step < b.past.far, example, model: shown, taught: b.taught,
      target: b.target, done: step >= b.target,
    });
  }, [slow]);

  const mark = () => {
    const b = box.current, began = Date.now(), last = b.marks[b.marks.length - 1];
    if (last && last.step >= b.run.steps) return; // gone back, and through the same steps again
    const report = evaluate(b.model, UNSEEN);
    // the training score is taken on up to 100 of the pictures it is learning from
    const own = TRAIN.slice(0, Math.min(b.settings.examples, 100));
    b.marks.push({ step: b.run.steps, unseen: report.accuracy, loss: report.loss, confusion: report.confusion, training: accuracy(b.model, own),
      moved: accuracy(b.model, MOVED), size: b.model.size() });
    // A model that is slow to mark is marked less often, so the screen keeps moving.
    b.markEvery = Date.now() - began > 40 ? 5 * MARK_EVERY : MARK_EVERY;
    // Keep the list bounded on a long run: thin out the oldest marks.
    if (b.marks.length > 300) b.marks = b.marks.filter((m, i) => i >= 200 || i % 2 === 0);
  };

  const record = () => {
    const b = box.current;
    if (!b.model || b.run.steps < 50) return;
    const last = b.marks[b.marks.length - 1];
    setRuns((r) => [...r, { settings: b.settings, steps: last.step, unseen: last.unseen, moved: last.moved, size: last.size }]);
  };

  const start = useCallback((settings, seed = 1) => {
    const b = box.current;
    record();
    b.quick = b.quick || (!!b.run && b.run.steps >= lengthOf(b.settings)); // as in useSim.js
    const random = seededRandom(seed);
    Object.assign(b, {
      settings, random, runId: (b.runId || 0) + 1, model: MODELS[settings.model].create(random), marks: [],
      taught: null, notice: null, teachings: 0, target: lengthOf(settings), example: { ...UNSEEN[0], source: UNSEEN[0], kind: 'unseen' },
    });
    // the picture that is followed: a clear round 0, or another one that this model reads wrongly at the start
    const followed = TRAIN.find((e) => e.label === 0 && best(b.model.forward(e.x).p) !== 0) || TRAIN.find((e) => best(b.model.forward(e.x).p) !== e.label) || TRAIN[0];
    // what core/rewind.js saves and puts back: the model and its random numbers
    b.run = { steps: 0, random, model: b.model, step: () => { b.model = b.run.model; learnOnce(); } };
    b.past = new Rewind(b.run, lengthOf(settings));
    b.walker = { see: () => seeDigits(b.model, followed, settings.batch), step: () => learnOnce(), round: null, part: null };
    mark();
    draw();
    setPlaying(false);
  }, [draw]);

  // One correction from a handful of examples. The first of them is put on screen,
  // with the answer the model gave before it was corrected.
  const learnOnce = () => {
    const b = box.current, { examples, moved, rate, batch: many = BATCH } = b.settings;
    const batch = Array.from({ length: many }, () => {
      const e = TRAIN[Math.floor(b.random() * examples)];
      if (!moved) return e;
      return { x: shift(e.x, Math.floor(b.random() * 3) - 1, Math.floor(b.random() * 3) - 1), label: e.label };
    });
    b.example = { ...batch[0], source: batch[0], kind: 'training', asked: answer(b.model, batch[0].x) };
    b.taught = null;
    b.notice = null;
    b.model.learn(batch, rate, !!b.walker.round);
    b.run.steps++; b.past.note();
    if (b.run.steps % b.markEvery === 0) mark();
  };

  useEffect(() => { if (!active) setPlaying(false); }, [active]);
  useEffect(() => { start(DEFAULTS); }, [start]);

  useEffect(() => {
    const b = box.current;
    if (!playing) return undefined;
    if (b.run.steps >= b.target) b.target += lengthOf(b.settings); // Play after the end means: keep training
    const { walker } = b, can = slow && !!walker.see(), bySlow = () => can && (b.speed === 0 || (b.run.steps < FIRST_SLOW && !b.quick && b.speed < SPEEDS.length - 1) || midway(walker));
    let timer = null;
    const turn = () => {
      if (bySlow()) { const rest = b.speed === 0 || b.run.steps === 0 ? READ : PART; walk(walker, walker.see); draw(); if (b.run.steps >= b.target) setPlaying(false); else timer = setTimeout(turn, rest); return; }
      walker.round = null; walker.part = null;
      const perSecond = SPEEDS[b.speed], frames = Math.min(perSecond, 12);
      b.owed = (b.owed || 0) + perSecond / frames;
      while (b.owed >= 1 && b.run.steps < b.target) { learnOnce(); b.owed--; }
      draw();
      if (b.run.steps >= b.target) setPlaying(false); else timer = setTimeout(turn, 1000 / frames);
    };
    timer = setTimeout(turn, bySlow() ? 150 : 1000 / Math.min(SPEEDS[b.speed], 12));
    return () => clearTimeout(timer);
  }, [playing, speed, draw]);

  const stepOnce = () => { setPlaying(false); const b = box.current; if (b.run.steps >= b.target) b.target += lengthOf(b.settings); if (slow && b.walker.see()) walk(b.walker, b.walker.see); else learnOnce(); draw(); };
  // To any correction so far, one step back, and back to the beginning: as in useSim.js.
  const go = (step) => {
    setPlaying(false);
    const b = box.current;
    b.walker.round = null; b.walker.part = null;
    b.past.go(step); b.model = b.run.model; b.taught = null; b.notice = null;
    if (b.example) b.example = { ...b.example, asked: null }; // ask the model of that moment afresh
    draw();
  };
  const back = () => {
    const b = box.current, w = b.walker, { steps } = b.run, parts = slow && !!w.see(), shown = parts && !!w.round, last = shown && w.part === lastOf(w);
    if (!shown && (!parts || steps === 0)) { go(steps - 1); return; }
    if (shown && w.part === 0) { go(steps); return; }
    if (shown && !last) { setPlaying(false); w.part--; draw(); return; }
    go(steps - 1);
    do walk(w, w.see); while (w.part < lastOf(w) - (last ? 1 : 0));
    draw();
  };
  const [opening, setOpening] = useState(null), going = useRef(null);
  useEffect(() => () => clearTimeout(going.current), []);
  const open = (settings, seed, steps) => { // as in useSim.js
    clearTimeout(going.current); start(settings, seed);
    const b = box.current, run = b.runId; b.target = steps; setOpening(0);
    const more = () => {
      if (b.runId !== run) { setOpening(null); return; }
      const until = Date.now() + 40;
      while (b.run.steps < steps && Date.now() < until) learnOnce();
      if (b.run.steps >= steps) { mark(); setOpening(null); draw(); return; }
      setOpening(b.run.steps / steps);
      going.current = setTimeout(more, 0);
    };
    going.current = setTimeout(more, 0);
  };
  const restart = () => {
    const b = box.current;
    if (b.run.steps >= lengthOf(b.settings)) record();
    go(0);
    b.past.note(true); b.marks = b.marks.slice(0, 1); b.target = lengthOf(b.settings); b.runId++; b.teachings = 0;
    b.example = { ...UNSEEN[0], source: UNSEEN[0], kind: 'unseen' };
    draw();
  };
  // Putting a picture up pauses training, or the next training picture would replace it at once.
  const show = (example, notice = null) => { setPlaying(false); const b = box.current; b.example = example; b.taught = null; b.notice = notice; draw(); };
  const unseen = (e) => ({ ...e, source: e, kind: 'unseen' });
  const nextUnseen = () => show(unseen(UNSEEN[Math.floor(Math.random() * UNSEEN.length)]));
  const showMistake = () => {
    const b = box.current, shown = b.model;
    const from = Math.floor(Math.random() * UNSEEN.length);
    for (let k = 0; k < UNSEEN.length; k++) {
      const e = UNSEEN[(from + k) % UNSEEN.length];
      if (best(shown.forward(e.x).p) !== e.label) { show(unseen(e)); return; }
    }
    show(b.example, `It makes no mistakes on the ${UNSEEN.length} unseen pictures.`);
  };
  const nudge = () => { const b = box.current; if (b.example) show({ ...b.example, x: shift(b.example.x, 1, 0), source: null, asked: null, kind: 'moved' }); };
  const paint = (x) => show({ x, label: null, kind: 'drawn' });
  // One correction from the picture on screen alone, to see a single step of learning.
  const teach = () => {
    const b = box.current;
    if (!b.example || b.example.label === null) return;
    setPlaying(false);
    const before = b.model.forward(b.example.x).p;
    // `source` is the stored picture itself, so a memory model can tell it already has it.
    b.model.learn([b.example.source || { x: b.example.x, label: b.example.label }], b.settings.rate);
    b.teachings++; b.past.note(true); b.marks = b.marks.filter((m) => m.step <= b.run.steps); // this correction is no step: what came later is no longer true
    b.walker.round = null; b.walker.part = null;
    b.example = { ...b.example, asked: null };
    b.taught = { before, wasUnseen: b.example.kind === 'unseen' };
    draw();
  };

  return { view, runs, playing, speed, setPlaying, setSpeed, start, stepOnce, go, back, restart, open, opening, nextUnseen, showMistake, nudge, paint, teach };
}
