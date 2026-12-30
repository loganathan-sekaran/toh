// Runs the digits lesson: trains the chosen model a few examples at a time, marks it on
// pictures it has never seen, and keeps snapshots so training can be looked back over.
import { useCallback, useEffect, useRef, useState } from 'react';
import { ALL } from './core/digit-pictures';
import { seeDigits } from './core/atwork';
import { midway, walk } from './core/walk';
import { FIRST_SLOW, PART, READ } from './useSim';
import { MODELS, accuracy, best, evaluate, seededRandom, shift } from './core/digits';

const TRAIN = ALL.slice(0, 1200);
// Pictures no model is ever trained on, and the same pictures moved one pixel to the right.
export const UNSEEN = ALL.slice(1200, 1500);
export const MOVED = UNSEEN.map((e) => ({ x: shift(e.x, 1, 0), label: e.label }));

export const DEFAULTS = { model: 'conv', rate: 0.1, examples: 1200, moved: false };
export const BATCH = 16, MARK_EVERY = 10, LESSON_STEPS = 600;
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
    const b = box.current, w = b.walker, atWork = !slow || !w || b.lookAt !== null ? null : w.round ? { view: w.round, part: w.part } : { view: w.see(), part: -1 }, at = b.lookAt === null ? b.marks.length - 1 : b.lookAt;
    const shown = b.lookAt === null ? b.model : b.model.at(b.marks[at].saved);
    // A training picture keeps the answer the model gave before that correction.
    const example = b.example && { ...b.example, ...(b.example.asked || answer(shown, b.example.x)) };
    setView({
      runId: b.runId, atWork: atWork && atWork.view ? atWork : null, settings: b.settings, step: b.lookAt === null ? b.step : b.marks[at].step, frontier: b.step, lookingBack: b.lookAt !== null,
      notice: b.notice, version: `${b.runId}-${b.step}-${b.teachings}-${b.lookAt}`,
      marks: b.marks, at, example, model: shown, taught: b.lookAt === null ? b.taught : null,
      target: b.target, done: b.step >= b.target,
    });
  }, [slow]);

  const mark = () => {
    const b = box.current, began = Date.now();
    const report = evaluate(b.model, UNSEEN);
    // the training score is taken on up to 100 of the pictures it is learning from
    const own = TRAIN.slice(0, Math.min(b.settings.examples, 100));
    b.marks.push({ step: b.step, unseen: report.accuracy, loss: report.loss, confusion: report.confusion, training: accuracy(b.model, own),
      moved: accuracy(b.model, MOVED), size: b.model.size(), saved: b.model.save() });
    // A model that is slow to mark is marked less often, so the screen keeps moving.
    b.markEvery = Date.now() - began > 40 ? 5 * MARK_EVERY : MARK_EVERY;
    // Keep the list bounded on a long run: thin out the oldest marks.
    if (b.marks.length > 300) b.marks = b.marks.filter((m, i) => i >= 200 || i % 2 === 0);
  };

  const record = () => {
    const b = box.current;
    if (!b.model || b.step < 50) return;
    const last = b.marks[b.marks.length - 1];
    setRuns((r) => [...r, { settings: b.settings, steps: last.step, unseen: last.unseen, moved: last.moved, size: last.size }]);
  };

  const start = useCallback((settings, seed = 1) => {
    const b = box.current;
    record();
    const random = seededRandom(seed);
    Object.assign(b, {
      settings, random, runId: (b.runId || 0) + 1, model: MODELS[settings.model].create(random), step: 0, marks: [],
      lookAt: null, taught: null, notice: null, teachings: 0, target: LESSON_STEPS, example: { ...UNSEEN[0], source: UNSEEN[0], kind: 'unseen' },
    });
    // the picture that is followed: a clear round 0, or another one that this model reads wrongly at the start
    const followed = TRAIN.find((e) => e.label === 0 && best(b.model.forward(e.x).p) !== 0) || TRAIN.find((e) => best(b.model.forward(e.x).p) !== e.label) || TRAIN[0], { model } = b;
    b.walker = { see: () => seeDigits(model, followed), step: () => learnOnce(), round: null, part: null };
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
    b.example = { ...batch[0], source: batch[0], kind: 'training', asked: answer(b.model, batch[0].x) };
    b.taught = null;
    b.notice = null;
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
    const { walker } = b, can = slow && !!walker.see(), bySlow = () => can && (b.speed === 0 || b.step < FIRST_SLOW || midway(walker));
    let timer = null;
    const turn = () => {
      if (bySlow()) { const rest = b.speed === 0 || b.step === 0 ? READ : PART; walk(walker, walker.see); draw(); if (b.step >= b.target) setPlaying(false); else timer = setTimeout(turn, rest); return; }
      walker.round = null; walker.part = null;
      const perSecond = SPEEDS[b.speed], frames = Math.min(perSecond, 12);
      b.owed = (b.owed || 0) + perSecond / frames;
      while (b.owed >= 1 && b.step < b.target) { learnOnce(); b.owed--; }
      draw();
      if (b.step >= b.target) setPlaying(false); else timer = setTimeout(turn, 1000 / frames);
    };
    timer = setTimeout(turn, bySlow() ? 150 : 1000 / Math.min(SPEEDS[b.speed], 12));
    return () => clearTimeout(timer);
  }, [playing, speed, draw]);

  const stepOnce = () => { setPlaying(false); const b = box.current; b.lookAt = null; if (b.step >= b.target) b.target += LESSON_STEPS; if (slow && b.walker.see()) walk(b.walker, b.walker.see); else learnOnce(); draw(); };
  // Look at the model as it was at an earlier mark. null = now.
  const look = (index) => {
    setPlaying(false);
    const b = box.current;
    b.lookAt = index >= b.marks.length - 1 ? null : index;
    if (b.example) b.example = { ...b.example, asked: null }; // ask the model of that moment afresh
    draw();
  };
  // Putting a picture up pauses training, or the next training picture would replace it at once.
  const show = (example, notice = null) => { setPlaying(false); const b = box.current; b.example = example; b.taught = null; b.notice = notice; draw(); };
  const unseen = (e) => ({ ...e, source: e, kind: 'unseen' });
  const nextUnseen = () => show(unseen(UNSEEN[Math.floor(Math.random() * UNSEEN.length)]));
  const showMistake = () => {
    const b = box.current, shown = b.lookAt === null ? b.model : b.model.at(b.marks[b.lookAt].saved);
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
    b.lookAt = null;
    const before = b.model.forward(b.example.x).p;
    // `source` is the stored picture itself, so a memory model can tell it already has it.
    b.model.learn([b.example.source || { x: b.example.x, label: b.example.label }], b.settings.rate);
    b.teachings++;
    b.walker.round = null; b.walker.part = null;
    b.example = { ...b.example, asked: null };
    b.taught = { before, wasUnseen: b.example.kind === 'unseen' };
    draw();
  };

  return { view, runs, playing, speed, setPlaying, setSpeed, start, stepOnce, look, nextUnseen, showMistake, nudge, paint, teach };
}
