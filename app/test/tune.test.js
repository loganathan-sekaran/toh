// Doing better than the standard settings: see core/tune.js.
const test = require('node:test');
const assert = require('node:assert/strict');
const { MOST, TUNE, better, fixedIn, mainOf, noted, stepOf, told } = require('../core/tune');
const { BY_KEY } = require('../lessons');
const { LESSONS, trains } = require('../path');
const { Learner } = require('../core/learner');
const { MODELS } = require('../core/models');
const { GAMES } = require('../games');
const { flowOf } = require('../core/flow');

const KEYS = LESSONS.filter((l) => trains(l.key)).map((l) => l.key);
const score = (key, change) => { const lesson = BY_KEY[key], sim = lesson.create({ ...lesson.defaults, ...change }, 1); while (!sim.finished && sim.steps < lesson.steps) sim.step(); return sim.scores()[mainOf(key).key]; };

test('every lesson with a model says whether there is room, and names only settings that it has', () => {
  assert.deepEqual(Object.keys(TUNE).sort(), [...KEYS].sort());
  for (const key of KEYS) {
    const to = TUNE[key], lesson = BY_KEY[key];
    assert.ok(to.room ? to.hint && to.better && !to.tried : to.tried > 1 && !to.hint, key);
    if (lesson) for (const name of [...fixedIn(key), ...Object.keys(to.better || {})]) assert.ok(lesson.settings.some((s) => s.key === name), `${key}: ${name}`);
    for (const [name, v] of Object.entries((lesson && to.better) || {})) { const s = lesson.settings.find((one) => one.key === name); assert.ok(s.options ? s.options[v] : s.values.includes(v), `${key}: ${name} ${v}`); assert.ok(!fixedIn(key).includes(name), `${key}: ${name} is fixed`); }
  }
});

test('where a lesson says that there is room, the change behind its hint is really better', { timeout: 120000 }, () => {
  for (const key of KEYS.filter((k) => BY_KEY[k] && TUNE[k].room)) assert.ok(better(mainOf(key), score(key, TUNE[key].better), score(key, {})), key);
});

test('the same for the puzzles, which are counted in attempts', () => {
  for (const key of ['river', 'hanoi']) {
    const attempts = (change) => {
      const game = GAMES[key], s = { model: 'reader', rate: 0.01, curiosity: 0.1, practiceMoves: 120, notes: 16, ...change }, learner = new Learner(game.puzzle, { ...s, seed: 7, createNetwork: (p, random) => MODELS[s.model].create(p, random, s) });
      let at = 0, n = 0;
      while (at < game.sizes.length && n < MOST) { n++; if (learner.round(game.sizes[at]).mastered) at++; }
      return n;
    };
    assert.ok(better(mainOf(key), attempts(TUNE[key].better), attempts({})), key);
  }
  assert.equal(mainOf('river').format(MOST), 'not learned');
  assert.equal(mainOf('river').format(9), '9 attempts');
  assert.equal(mainOf('digits').format(0.9533), '95.3%');
});

const main = { better: 'high', format: (v) => `${Math.round(100 * v)}%` }, standard = { pattern: 'ring', mistakes: 'some', trees: 1 }, NAMES = { pattern: 'Choose the pattern', mistakes: 'Wrong "labels"' };
const runs = (...list) => list.reduce((all, [settings, seed, v]) => noted(all, 'tree', main, standard, { settings: { ...standard, ...settings }, seed, score: v }), {});
const say = (all) => told('tree', main, all.tree, NAMES);

test('a run is compared with the standard one that had the same luck, and the best is kept', () => {
  assert.equal(say({}).standard, null);
  assert.equal(say({}).said, null);
  assert.equal(say(runs([{}, 1, 0.8])).standard, '80%');
  const won = runs([{}, 1, 0.8], [{ trees: 5 }, 1, 0.9]);
  assert.match(say(won).said, /^Better! 90% against 80%/);
  assert.equal(say(won).good, true);
  assert.equal(say(won).best, '90%');
  const lost = noted(won, 'tree', main, standard, { settings: { ...standard, trees: 25 }, seed: 1, score: 0.7 });
  assert.match(say(lost).said, /^Not better: 70% against 80%/);
  assert.equal(say(lost).best, '90%'); // the best one stays
  assert.match(say(runs([{}, 1, 0.8], [{ trees: 5 }, 1, 0.801])).said, /^The same result/); // what reads the same is the same
  assert.equal(better({ ...main, better: 'low' }, 0.1, 0.2), true);
});

test('other luck or another task is not compared', () => {
  assert.match(say(runs([{}, 1, 0.8], [{ trees: 5 }, 2, 0.9])).said, /Train the standard settings once with the same luck/);
  const easier = runs([{}, 1, 0.8], [{ pattern: 'sides' }, 1, 1]);
  assert.equal(say(easier).said, 'This run got 100%, but on another task: "Choose the pattern" changed. So it cannot be compared.');
  assert.equal(say(easier).best, null);
  assert.match(say(easier).keep, /^Leave "Choose the pattern" and "Wrong labels" as they are, because they change/);
  assert.match(told('squeeze', main).keep, /as it is, because it changes/);
  assert.equal(told('nextword', main).keep, null);
  assert.match(told('line', main).task, /we tried 18 mixes, and none was clearly better/);
});

test('the step on the overview: after the training, and done when it is better, or where nothing better exists, when it was tried', () => {
  const won = runs([{}, 1, 0.8], [{ trees: 5 }, 1, 0.9]).tree, lost = runs([{}, 1, 0.8], [{ trees: 5 }, 1, 0.7]).tree;
  assert.match(stepOf('tree', main).note, /^After its training/);
  assert.deepEqual(stepOf('tree', main, won, true), { done: true, note: 'You did better than the standard settings: 90%.' });
  assert.match(stepOf('tree', main, lost, true).note, /^Not better yet/);
  assert.match(stepOf('tree', main, {}, true).note, /try to beat the standard ones/);
  assert.equal(stepOf('line', main, {}, true).done, false);
  assert.equal(stepOf('line', main, lost, true).done, true);
});

test('the overview has the look before the training and the step after it, and nothing waits for them', () => {
  const given = { trains: true, prepares: true, challenge: true, read: true, tune: { done: false, note: 'Try.' } };
  let flow = flowOf(given);
  assert.deepEqual(flow.steps.map((s) => [s.key, s.state]), [['lesson', 'done'], ['before', 'now'], ['train', 'open'], ['quiz', 'locked'], ['deep', 'locked'], ['tune', 'open']]);
  flow = flowOf({ ...given, prepared: true });
  assert.deepEqual(flow.steps.slice(1, 3).map((s) => s.state), ['done', 'now']);
  flow = flowOf({ ...given, trained: true, tune: { done: true, note: 'Done.' } }); // trained before this step existed
  assert.equal(flow.steps[1].state, 'done');
  assert.equal(flow.steps[5].state, 'done');
});
