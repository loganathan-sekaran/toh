// Runs the learner and plays back everything it does, one move at a time.
import { useCallback, useEffect, useRef, useState } from 'react';
import { Learner } from './core/learner';
import { hanoi, fewestMoves } from './core/hanoi';

export const LAST_SIZE = 8;
export const DEFAULTS = { rate: 0.01, curiosity: 0.1, practiceMoves: 120, notes: 16 };
// Milliseconds per move, slowest to fastest.
export const SPEEDS = [1600, 900, 450, 200, 80, 25, 4];

// Tests the finished network on puzzles far bigger than anything it practised on.
function challenge(learner, size, count = 500) {
  let good = 0;
  for (let i = 0; i < count; i++) {
    let position;
    do position = hanoi.scramble(size, Math.random); while (hanoi.isSolved(position));
    const next = hanoi.play(position, learner.network.ranked(position)[0]);
    if (next && fewestMoves(next) === fewestMoves(position) - 1) good++;
  }
  return good / count;
}

const describe = (r) => {
  if (!r.solved) return 'circles';
  if (r.refused) return 'slips';
  return r.moves === fewestMoves(r.events[0].position) ? 'best' : 'long';
};

export function useTrainer() {
  const [view, setView] = useState(null);
  const [history, setHistory] = useState([]);
  const [runs, setRuns] = useState([]);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(3);
  const [showPractice, setShowPractice] = useState(false);
  const box = useRef({}); // everything the timer needs, kept out of React
  Object.assign(box.current, { playing, speed, showPractice });

  const draw = useCallback(() => {
    const b = box.current, { script } = b;
    setView({
      runId: b.runId, size: script.size, kind: script.kind, attempt: script.attempt, test: !!script.test,
      fewest: script.events.length ? fewestMoves(script.events[0].position) : 0,
      position: b.position, last: b.last, index: b.index, total: script.events.length,
      moves: b.moves, refused: b.refused, outcome: b.outcome, delay: SPEEDS[b.speed],
      done: b.done, replaying: !!b.after, practised: b.learner.totalMoves, settings: b.settings,
      mastered: b.result.mastered, shaken: b.result.shaken,
      result: script.result, notes: b.settings.notes,
    });
  }, []);

  const load = useCallback((script) => {
    const b = box.current;
    Object.assign(b, {
      script, index: 0, moves: 0, refused: 0, outcome: null, last: null,
      position: script.events.length ? script.events[0].position : hanoi.start(script.size),
    });
  }, []);

  const nextAttempt = useCallback(() => {
    const b = box.current;
    const result = b.learner.round(b.size);
    b.attempt++;
    b.result = { ...result, attempt: b.attempt, outcome: describe(result) };
    load({ kind: 'attempt', size: result.size, attempt: b.attempt, events: result.events, result: b.result });
  }, [load]);

  const start = useCallback((settings, seed) => {
    const b = box.current;
    clearTimeout(b.timer);
    if (b.learner && !b.done && b.attempt > 5) { // keep a note of runs that were given up on
      const given = { attempts: b.attempt, reached: b.size, settings: b.settings, seed: b.seed };
      setRuns((r) => [...r, given]);
    }
    Object.assign(b, {
      learner: new Learner(hanoi, { ...settings, seed }), settings, seed,
      runId: (b.runId || 0) + 1, size: 1, attempt: 0, done: null, after: null,
    });
    setHistory([]);
    nextAttempt();
    draw();
    setPlaying(true);
  }, [draw, nextAttempt]);

  // Move forward by one event. Returns how long to rest, in "moves".
  const advance = useCallback(() => {
    const b = box.current, { script } = b;
    if (b.index < script.events.length) {
      const e = script.events[b.index++];
      b.last = e;
      if (e.next) { b.position = e.next; b.moves++; } else b.refused++;
      // Practice is a series of short games; jump to the next scrambled position when one ends.
      const following = script.events[b.index];
      if (script.kind === 'practice' && following) b.position = following.position;
      return 1;
    }
    if (script.kind === 'attempt' && !b.outcome) {
      b.outcome = script.outcome || b.result.outcome;
      if (!b.after) setHistory((h) => [...h, b.result]);
      return 2.5;
    }
    if (b.after) { // a replay has finished: go back to where training was
      Object.assign(b, b.after, { after: null });
      return b.done ? null : 1;
    }
    const { result } = b;
    if (script.kind === 'attempt' && result.mastered) {
      if (b.size === LAST_SIZE) {
        b.done = {
          attempts: b.attempt, practised: b.learner.totalMoves,
          practisedSizes: Object.keys(b.learner.books).map(Number),
          fifty: challenge(b.learner, 50),
        };
        setRuns((r) => [...r, { ...b.done, settings: b.settings, seed: b.seed }]);
        return null;
      }
      b.size++;
    } else if (script.kind === 'attempt' && result.practice && b.showPractice) {
      load({ kind: 'practice', size: script.size, attempt: script.attempt, events: result.practice, result });
      return 1;
    }
    nextAttempt();
    return 1;
  }, [load, nextAttempt]);

  // The clock.
  useEffect(() => {
    const b = box.current;
    if (!playing) return undefined;
    let stopped = false;
    const tick = () => {
      const delay = SPEEDS[b.speed];
      let rest = 0;
      // At top speeds several moves fit in one screen refresh.
      const together = Math.max(1, Math.round(16 / delay));
      for (let i = 0; i < together && rest !== null && rest <= 1; i++) rest = advance();
      draw();
      if (stopped) return;
      if (rest === null) { setPlaying(false); return; }
      b.timer = setTimeout(tick, rest > 1 ? Math.max(140, rest * delay) : delay);
    };
    b.timer = setTimeout(tick, SPEEDS[b.speed]);
    return () => { stopped = true; clearTimeout(b.timer); };
  }, [playing, speed, advance, draw, view && view.runId]);

  useEffect(() => { start(DEFAULTS, 7); }, [start]);

  const step = () => { setPlaying(false); if (!box.current.done || box.current.after) { advance(); draw(); } };
  const skip = () => {
    const b = box.current;
    if (b.done && !b.after) return;
    while (b.index < b.script.events.length) advance();
    draw();
  };
  const replay = (item) => {
    const b = box.current;
    const keep = b.after || (({ script, index, moves, refused, outcome, last, position }) => (
      { script, index, moves, refused, outcome, last, position }))(b);
    load({ kind: 'attempt', size: item.size, attempt: item.attempt, events: item.events, outcome: item.outcome, test: item.test, result: item });
    b.after = keep;
    draw();
    setPlaying(true);
  };
  // A fresh game from a mixed-up position, to see whether it follows a rule or a memory.
  const tryScrambled = (size) => {
    const b = box.current;
    let position;
    do position = hanoi.scramble(size, Math.random); while (fewestMoves(position) < 2 ** (size - 1));
    const result = b.learner.explain(b.learner.attempt(size, position));
    replay({ ...result, attempt: 0, test: true, outcome: describe(result) });
  };

  return {
    view, history, runs, playing, speed, showPractice, seed: box.current.seed,
    setPlaying, setSpeed, setShowPractice, step, skip, replay, start, tryScrambled,
  };
}
