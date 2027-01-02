// Runs the learner and turns everything it does into a timeline that can be played,
// paused, and stepped forwards or backwards.
//
// The timeline is a list of rounds. A round is one attempt and, if that failed, the
// practice and study that followed. Each of those is a "scene" with a number of steps.
// A new round is only worked out when playback reaches the end of the last one.
import { useCallback, useEffect, useRef, useState } from 'react';
import { Learner } from './core/learner';
import { GAMES } from './games';
import { MODELS } from './core/models';
import { standardOf } from './core/standard';

export const DEFAULTS = standardOf('hanoi');
// Milliseconds per step, slowest to fastest.
export const SPEEDS = [1600, 900, 450, 200, 80, 25, 4];
export const MAX_ATTEMPTS = 300; // a run that has not finished by then is stopped
const KEEP_DETAIL = 60; // older rounds keep their attempt but drop the rest, to save memory
export const STUDY_STEPS = 3; // compare, trace the blame back, change the weights

// Tests the finished network on puzzles far bigger than anything it practised on.
function challenge(learner, game, size, count = 500) {
  const { puzzle, fewest } = game;
  let good = 0;
  for (let i = 0; i < count; i++) {
    let position;
    do position = puzzle.scramble(size, Math.random); while (puzzle.isSolved(position));
    const next = puzzle.play(position, learner.network.ranked(position)[0]);
    if (next && fewest(next) === fewest(position) - 1) good++;
  }
  return good / count;
}

const describe = (r, game) => {
  if (!r.solved) return 'circles';
  if (r.refused) return 'slips';
  return r.moves === game.fewest(r.events[0].position) ? 'best' : 'long';
};

const stepsIn = (round, kind) => (kind === 'study' ? STUDY_STEPS : kind === 'practice' ? round.practice.length : round.events.length);

export function useTrainer(game = DEFAULTS.game) {
  const [view, setView] = useState(null);
  const [history, setHistory] = useState([]);
  const [runs, setRuns] = useState([]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(3);
  const [showPractice, setShowPractice] = useState(true);
  const box = useRef({}); // everything the timer needs, kept out of React
  Object.assign(box.current, { playing, speed, showPractice });

  const scenes = (round) => {
    if (round.test || round.mastered || round.trimmed) return ['attempt'];
    return box.current.showPractice ? ['attempt', 'practice', 'study'] : ['attempt', 'study'];
  };

  const draw = useCallback(() => {
    const b = box.current;
    const round = b.test || b.rounds[b.r], kind = scenes(round)[b.s] || 'attempt';
    const events = kind === 'practice' ? round.practice : round.events;
    const steps = stepsIn(round, kind), i = Math.min(b.i, steps);
    const last = kind !== 'study' && i > 0 ? events[i - 1] : null;
    let position, moves = 0, refused = 0;
    if (kind === 'study') {
      position = round.study.example ? round.study.example.position : round.events[0].position;
    } else {
      position = last ? last.next || last.position : events[0].position;
      for (let k = 0; k < i; k++) if (events[k].next) moves++; else refused++;
    }
    const atEnd = !b.test && b.r === b.rounds.length - 1 && b.s === scenes(round).length - 1 && i === steps;
    setView({
      runId: b.runId, kind, test: !!b.test, round, size: position.length, attempt: round.attempt,
      step: i, steps, last, position, moves, refused, delay: SPEEDS[b.speed], jump: b.jump,
      outcome: kind === 'attempt' && i === steps ? round.outcome : null,
      fewest: b.game.fewest(round.events[0].position), game: b.settings.game,
      done: b.done && !b.done.gaveUp ? b.done : null, gaveUp: b.done && b.done.gaveUp ? b.done : null, ended: !!b.done && atEnd, atStart: !b.test && b.r === 0 && b.s === 0 && i === 0,
      practised: b.learner.totalMoves, notes: b.settings.notes, model: b.settings.model, settings: b.settings,
    });
    b.jump = false;
  }, []);

  // How far the learning carries: marks on sizes that nobody practises, where the puzzle
  // has any and the model can take them in.
  const mark = (which) => {
    const b = box.current, size = b.game[which];
    return size && MODELS[b.settings.model].largest >= size ? challenge(b.learner, b.game, size) : null;
  };

  // Work out the next round. Only happens at the very end of the timeline.
  const nextRound = useCallback(() => {
    const b = box.current, previous = b.rounds[b.rounds.length - 1];
    const { sizes } = b.game;
    const size = previous ? sizes[sizes.indexOf(previous.size) + (previous.mastered ? 1 : 0)] : sizes[0];
    const result = b.learner.round(size);
    b.rounds.push({ ...result, attempt: b.rounds.length + 1, outcome: describe(result, b.game) });
    const old = b.rounds[b.rounds.length - 1 - KEEP_DETAIL];
    if (old && !old.trimmed) {
      Object.assign(old, { trimmed: true, practice: null, study: null, before: null, after: null });
      old.events.forEach((e) => { e.glow = null; });
    }
  }, []);

  const start = useCallback((settings, seed, play = true) => {
    const b = box.current;
    clearTimeout(b.timer);
    if (b.learner && !b.done && b.rounds.length > 5) { // keep a note of runs that were given up on
      const given = { attempts: b.rounds.length, reached: b.rounds[b.rounds.length - 1].size, bigger: mark('bigger'), settings: b.settings, seed: b.seed };
      setRuns((r) => [...r, given]);
    }
    Object.assign(b, {
      game: GAMES[settings.game],
      learner: new Learner(GAMES[settings.game].puzzle, { ...settings, seed, createNetwork: (p, random) => MODELS[settings.model].create(p, random, settings) }), settings, seed,
      runId: (b.runId || 0) + 1, rounds: [], r: 0, s: 0, i: 0, done: null, test: null, jump: true,
    });
    setHistory([]);
    nextRound();
    draw();
    setPlaying(play);
  }, [draw, nextRound]);

  // Leave a test and go back to the scene that was showing before it. The scene is
  // remembered by name, because hiding practice changes the numbering.
  const leaveTest = () => {
    const b = box.current, list = scenes(b.rounds[b.resume.r]);
    const s = list.indexOf(b.resume.kind);
    Object.assign(b, { test: null, r: b.resume.r, s: s < 0 ? list.length - 1 : s, i: s < 0 ? 0 : b.resume.i, jump: true });
  };

  // One step forward. Returns how long to rest (in steps), or null when there is nothing more.
  const advance = useCallback(() => {
    const b = box.current, round = b.test || b.rounds[b.r], list = scenes(round), kind = list[b.s];
    const steps = stepsIn(round, kind);
    if (b.i < steps) {
      b.i++;
      if (kind === 'study') return 6;
      if (kind === 'practice') { // practice is many short games: no flying between them
        const e = round.practice[b.i - 1], before = round.practice[b.i - 2];
        if (before && (before.next || before.position) !== e.position) b.jump = true;
      }
      if (kind === 'attempt' && b.i === steps) {
        if (b.test) return null; // stay on the result until asked to go on
        if (!round.revealed) { round.revealed = true; setHistory((h) => [...h, round]); }
        return 2.5;
      }
      return 1;
    }
    b.jump = true;
    if (b.test) { leaveTest(); return 1; } // back to where training was
    if (b.s < list.length - 1) { b.s++; b.i = 0; return 1; }
    if (b.r === b.rounds.length - 1) {
      if (b.done) return null;
      if (b.rounds.length >= MAX_ATTEMPTS && !round.mastered) {
        b.done = { gaveUp: true, attempts: b.rounds.length, reached: round.size, bigger: mark('bigger') };
        setRuns((r) => [...r, { ...b.done, settings: b.settings, seed: b.seed }]);
        return null;
      }
      if (round.mastered && round.size === b.game.sizes[b.game.sizes.length - 1]) {
        b.done = {
          attempts: b.rounds.length, practised: b.learner.totalMoves,
          practisedSizes: Object.keys(b.learner.books).map(Number),
          bigger: mark('bigger'), far: mark('far'),
        };
        setRuns((r) => [...r, { ...b.done, settings: b.settings, seed: b.seed }]);
        return null;
      }
      nextRound();
    }
    b.r++; b.s = 0; b.i = 0;
    return 1;
  }, [nextRound]);

  // One step back.
  const retreat = useCallback(() => {
    const b = box.current;
    if (b.i > 0) { b.i--; if (scenes(b.test || b.rounds[b.r])[b.s] === 'practice') b.jump = true; return; }
    b.jump = true;
    if (b.test) { leaveTest(); return; }
    if (b.s > 0) b.s--;
    else if (b.r > 0) { b.r--; b.s = scenes(b.rounds[b.r]).length - 1; } else return;
    const round = b.rounds[b.r];
    b.i = stepsIn(round, scenes(round)[b.s]);
  }, []);

  // The clock.
  useEffect(() => {
    const b = box.current;
    if (!playing) return undefined;
    let stopped = false;
    const tick = () => {
      const delay = SPEEDS[b.speed];
      let rest = 0;
      // At top speeds several steps fit in one screen refresh.
      const together = Math.max(1, Math.round(16 / delay));
      for (let k = 0; k < together && rest !== null && rest <= 1; k++) rest = advance();
      draw();
      if (stopped) return;
      if (rest === null) { setPlaying(false); return; }
      b.timer = setTimeout(tick, rest > 1 ? Math.max(60, rest * delay) : delay);
    };
    b.timer = setTimeout(tick, SPEEDS[b.speed]);
    return () => { stopped = true; clearTimeout(b.timer); };
  }, [playing, speed, advance, draw, view && view.runId]);

  // A lesson opens paused, on its introduction.
  useEffect(() => { start({ ...DEFAULTS, game }, 7, false); }, [start]);
  // Hiding practice while it is on screen moves on to the study that follows it.
  useEffect(() => {
    const b = box.current;
    if (!b.rounds || b.test) return;
    const list = scenes(b.rounds[b.r]);
    if (b.s > 0) { b.s = list.length - 1; b.i = 0; b.jump = true; draw(); }
  }, [showPractice, draw]);

  // A kept model: it is trained again from its settings and its start, out of sight, and comes out as it was.
  const [opening, setOpening] = useState(null), going = useRef(null);
  useEffect(() => () => clearTimeout(going.current), []);
  const open = (settings, seed) => {
    start(settings, seed, false); setOpening(0);
    const more = () => {
      const b = box.current, until = Date.now() + 40; let rest = 1;
      while (rest !== null && Date.now() < until) rest = advance();
      b.jump = true;
      if (rest === null) { setOpening(null); draw(); return; }
      setOpening((b.game.sizes.indexOf(b.rounds[b.r].size) + 0.5) / b.game.sizes.length);
      going.current = setTimeout(more, 0);
    };
    going.current = setTimeout(more, 0);
  };
  const step = () => { setPlaying(false); advance(); draw(); };
  const back = () => { setPlaying(false); retreat(); draw(); };
  // Jump to the end of this stage, or on to the next one if already there.
  const skip = () => {
    const b = box.current, round = b.test || b.rounds[b.r];
    const steps = stepsIn(round, scenes(round)[b.s]);
    if (b.i < steps) { while (b.i < steps) advance(); b.jump = true; } else advance();
    if (b.test && b.i === steps) setPlaying(false); // stay on the test's result
    draw();
  };
  // Go back to an earlier attempt and watch from there.
  const replay = (round) => {
    const b = box.current;
    Object.assign(b, { test: null, r: round.attempt - 1, s: 0, i: 0, jump: true });
    draw();
    setPlaying(true);
  };
  // A fresh game from a mixed-up position, to see whether it follows a rule or a memory.
  const tryScrambled = (size) => {
    const b = box.current;
    const position = b.game.hardStart(size, Math.random);
    const result = b.learner.explain(b.learner.attempt(size, position));
    if (!b.test) b.resume = { r: b.r, kind: scenes(b.rounds[b.r])[b.s], i: b.i };
    Object.assign(b, { test: { ...result, test: true, attempt: 0, outcome: describe(result, b.game) }, s: 0, i: 0, jump: true });
    draw();
    setPlaying(true);
  };

  return {
    view, history, runs, playing, speed, showPractice, seed: box.current.seed,
    setPlaying, setSpeed, setShowPractice, step, back, skip, replay, start, tryScrambled,
    trained: () => ({ game: box.current.settings.game, learner: box.current.learner, settings: box.current.settings, attempts: box.current.done && box.current.done.gaveUp ? MAX_ATTEMPTS : box.current.rounds.length }), opening, open, // the model itself, to be asked (core/begin.js)
  };
}
