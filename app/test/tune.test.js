// Settings of one's own, and the two that every model has: see core/tune.js, core/length.js and core/standard.js.
const test = require('node:test');
const assert = require('node:assert/strict');
const { TUNE, fixedIn, stepOf, told } = require('../core/tune');
const { HAS, batchWords, epochsOf, lengthWords, stepsOf } = require('../core/length');
const { compare, examine } = require('../core/exam');
const { viewOf } = require('../core/kept');
const { standardOf } = require('../core/standard');
const { BY_KEY } = require('../lessons');
const VALUES = require('../setting-values');
const { LESSONS, trains } = require('../path');
const { Learner } = require('../core/learner');
const { MODELS } = require('../core/models');
const { GAMES } = require('../games');
const { flowOf } = require('../core/flow');

const KEYS = LESSONS.filter((l) => trains(l.key)).map((l) => l.key);
const trained = (key, change) => { const lesson = BY_KEY[key], settings = { ...lesson.defaults, ...change }, sim = lesson.create(settings, 1); while (!sim.finished && sim.steps < stepsOf(lesson, settings)) sim.step(); return examine(key, sim); };

test('every lesson with a model says whether there is room, and names only settings that it has', () => {
  assert.deepEqual(Object.keys(TUNE).sort(), [...KEYS].sort());
  for (const key of KEYS) {
    const to = TUNE[key], lesson = BY_KEY[key];
    assert.equal(!!to.room, !!to.hint && !!to.better, key);
    if (lesson) for (const name of [...fixedIn(key), ...Object.keys(to.better || {})]) assert.ok(lesson.settings.some((s) => s.key === name), `${key}: ${name}`);
    for (const [name, v] of Object.entries((lesson && to.better) || {})) { const s = lesson.settings.find((one) => one.key === name); assert.ok(s.options ? s.options[v] : s.values.includes(v), `${key}: ${name} ${v}`); assert.ok(!fixedIn(key).includes(name), `${key}: ${name} is fixed`); }
    assert.match(told(key).task, to.room ? /leave room/ : /already do well/);
  }
});

test('where a lesson says that there is room, the change behind its hint is really better in the test', { timeout: 120000 }, () => {
  for (const key of KEYS.filter((k) => BY_KEY[k] && TUNE[k].room)) assert.equal(compare(key, trained(key, TUNE[key].better), trained(key, {})), 1, key);
  for (const game of ['river', 'hanoi']) {
    const run = (change) => {
      const s = { ...standardOf(game), ...change }, { puzzle, sizes } = GAMES[game], learner = new Learner(puzzle, { ...s, seed: 7, createNetwork: (p, random) => MODELS[s.model].create(p, random, s) }); let at = 0, n = 0;
      while (at < sizes.length && n < 300) { n++; if (learner.round(sizes[at]).mastered) at++; }
      return examine(game, { game, learner, settings: s, attempts: n });
    };
    assert.equal(compare(game, run(TUNE[game].better), run({})), 1, game);
  }
});

test('the length and the batch are settings of every model that learns step by step, and their standard is what the lesson had before', () => {
  for (const key of Object.keys(HAS).filter((k) => k !== 'digits')) {
    const lesson = BY_KEY[key]; assert.equal(stepsOf(lesson, lesson.defaults), lesson.steps, key);
    for (const name of ['steps', ...(HAS[key].batch ? ['batch'] : [])]) { const s = lesson.settings.find((one) => one.key === name); assert.ok(s.values.includes(lesson.defaults[name]), `${key}: ${name}`); for (const v of s.values) assert.match(s.show(v, lesson.defaults), /\d/); }
  }
  assert.equal(stepsOf(BY_KEY.tree, BY_KEY.tree.defaults), 40);
  assert.ok(VALUES.digits.steps.includes(standardOf('digits').steps) && VALUES.digits.batch.includes(standardOf('digits').batch));
  for (const key of ['studySteps', 'batch']) assert.ok(VALUES.puzzles[key].includes(standardOf('river')[key]));
});

test('epochs are counted from the corrections, the batch and the examples', () => {
  const s = BY_KEY.boundary.defaults; // 600 corrections of 24 dots, and there are 120
  assert.equal(epochsOf('boundary', s), 120);
  assert.equal(lengthWords('boundary', 'correction', { ...s, batch: 1 }), '600 corrections = 5 epochs');
  assert.equal(epochsOf('line', BY_KEY.line.defaults), 100); // all houses each time
  assert.equal(batchWords('line', BY_KEY.line.defaults), 'all 30 houses');
  assert.equal(batchWords('boundary', { ...s, batch: 1 }), '1 dot');
  assert.equal(epochsOf('gan', BY_KEY.gan.defaults), null);
  assert.equal(lengthWords('gan', 'round', BY_KEY.gan.defaults), '800 rounds');
  assert.match(lengthWords('meanings', 'correction', { ...BY_KEY.meanings.defaults, steps: 150 }), /0\.9 epochs/);
});

test('one neuron with small batches: the same houses however often one looks, others for the next correction, and it still learns', () => {
  const { create, defaults } = BY_KEY.line, sim = create({ ...defaults, batch: 3 }, 1), once = sim.look();
  assert.deepEqual(sim.look(), once); assert.equal(once.n, 3); assert.equal(once.all, 30); assert.ok(once.houses.some((h) => h.k === once.at));
  sim.step(); assert.notDeepEqual(sim.batch(), once.houses.map((h) => h.k));
  while (sim.steps < 100) sim.step();
  assert.ok(sim.scores().unseen < 0.35);
  const one = create({ ...defaults, batch: 1 }, 1); assert.equal(one.look().houses.length, 1);
});

const model = (n, accuracy, settings = {}) => ({ n, settings: { ...BY_KEY.tree.defaults, ...settings }, seed: 1, steps: n, accuracy, error: 0.3, tested: 1000, own: 0.9 });
const step = (list, key = 'tree') => stepOf(key, viewOf({ [key]: list }, key, BY_KEY[key].defaults, BY_KEY[key].defaults), true);
test('the step on the overview: after the training, and done when the own settings are better, or where that is hard, when they were tried', () => {
  assert.match(stepOf('tree', { models: [], best: null }).note, /^After its training/);
  assert.deepEqual(step([model(1, 0.8), model(2, 0.9, { trees: 5 })]), { done: true, note: 'Your settings beat the standard ones. 2 models kept.' });
  assert.match(step([model(1, 0.8), model(2, 0.7, { trees: 5 })]).note, /^Not better yet/);
  assert.match(step([model(1, 0.8)]).note, /try to beat the standard ones/);
  const line = (n, settings) => ({ ...model(n, 0.6), settings: { ...BY_KEY.line.defaults, ...settings } });
  assert.equal(step([line(1, {})], 'line').done, false);
  assert.equal(step([line(1, {}), line(2, { rate: 0.01 })], 'line').done, true);
  assert.match(told('tree', { pattern: 'Choose the "pattern"' }).keep, /^If you change "Choose the pattern", the task itself is another one/);
  assert.equal(told('nextword').keep, null);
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
