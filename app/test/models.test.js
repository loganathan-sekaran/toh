// Trained models: the test (core/exam.js), the comparison (core/kept.js) and what to change next (core/advice.js).
const test = require('node:test');
const assert = require('node:assert/strict');
const { EXAM, compare, examine, percent } = require('../core/exam');
const { MOST, drop, find, judged, keep, ranked, taskOf, viewOf } = require('../core/kept');
const { adviceOf, nameOf, next, shapeOf, valuesOf } = require('../core/advice');
const { fresh } = require('../core/begin');
const { stepsOf } = require('../core/length');
const { standardOf } = require('../core/standard');
const { BY_KEY } = require('../lessons');
const { LESSONS, trains } = require('../path');

const KEYS = LESSONS.filter((l) => trains(l.key)).map((l) => l.key), FEW = { gan: 300, diffusion: 300 };
const train = (key, change = {}, seed = 1) => { const lesson = BY_KEY[key], settings = { ...lesson.defaults, ...change }, sim = lesson.create(settings, seed), marks = [sim.scores()], steps = FEW[key] || stepsOf(lesson, settings); while (!sim.finished && sim.steps < steps) { sim.step(); if (sim.steps % Math.ceil(steps / 40) === 0) marks.push(sim.scores()); } return { sim, marks, settings, seed, steps: sim.steps }; };

test('every model has a test, and is better after its training than before it', { timeout: 120000 }, () => {
  assert.deepEqual(Object.keys(EXAM).sort(), [...KEYS].sort());
  for (const key of KEYS) {
    const e = EXAM[key]; assert.ok(e.test && e.right && e.error.name && e.error.about && e.error.format(0.5), key);
    const before = examine(key, fresh(key)); assert.ok(before.accuracy >= 0 && before.accuracy <= 1 && Number.isFinite(before.error) && before.n > 0, key);
    if (BY_KEY[key]) { const after = examine(key, train(key).sim); assert.ok(compare(key, after, before) > 0, `${key}: ${percent(before.accuracy)} to ${percent(after.accuracy)}`); if (after.own !== null) assert.ok(after.own > 0.5 && after.own <= 1, key); }
  }
});

test('the test is the same each time, another one on demand, and leaves the model as it was', () => {
  for (const key of ['line', 'boundary', 'attention', 'gan', 'diffusion', 'chess', 'maze']) {
    const { sim } = train(key, {}, 2), going = sim.random && sim.random.state, one = examine(key, sim);
    assert.deepEqual(examine(key, sim), one, key); if (sim.random) assert.equal(sim.random.state, going, `${key}: its own random numbers are not used up`);
    if (['line', 'boundary', 'gan'].includes(key)) assert.notDeepEqual(examine(key, sim, 99), one, key);
  }
});

test('a small difference that can be chance is none, and what reads the same is the same', () => {
  const r = (accuracy, error = 0.3, n = 1000) => ({ accuracy, error, n });
  assert.equal(compare('boundary', r(0.95), r(0.9)), 1); assert.equal(compare('boundary', r(0.9), r(0.95)), -1);
  assert.equal(compare('boundary', r(0.9), r(0.905)), 0); assert.equal(compare('flowers', r(0.96, 0.2, 50), r(0.94, 0.2, 50)), 0); // one flower of fifty
  assert.equal(compare('boundary', r(0.9, 0.1), r(0.9, 0.3)), 1); assert.equal(compare('boundary', r(0.9, 0.29), r(0.9, 0.3)), 0); // equal, and surer
  assert.equal(compare('line', r(0.5, 0.2), r(0.9, 0.3)), 1); // here the error decides
  assert.equal(compare('clusters', r(0.5, 0.1), r(0.5, 0.3)), 0); // more centres are not better
});

const kept = (...runs) => runs.reduce((all, [settings, seed, accuracy, steps = 7]) => keep(all, 'tree', { at: '2027-01-02', settings: { ...BY_KEY.tree.defaults, ...settings }, seed, steps, accuracy, error: 0.3, tested: 1000, own: 0.9, shape: null }, BY_KEY.tree.defaults), {});
const view = (all, settings = {}) => viewOf(all, 'tree', { ...BY_KEY.tree.defaults, ...settings }, BY_KEY.tree.defaults);

test('each model is marked against the best one before it, and one of them is the best', () => {
  const all = kept([{}, 1, 0.8], [{ trees: 5 }, 1, 0.9], [{ trees: 25 }, 1, 0.85], [{ trees: 25 }, 2, 0.902], [{ questions: 15 }, 1, 0.95]), { models, best } = view(all);
  assert.deepEqual(models.map((m) => m.verdict), ['first', 'better', 'worse', 'same', 'better']);
  assert.deepEqual(models.map((m) => m.before), [null, 1, 2, 2, 2]);
  assert.equal(best.n, 5); assert.equal(models.filter((m) => m.best).length, 1); assert.equal(models[0].standard, true);
  assert.deepEqual(ranked('tree', models).map((m) => m.n), [5, 4, 2, 3, 1]);
});

test('the same training is kept once, a deleted one is gone and its number is not used again, and another task is apart', () => {
  let all = kept([{}, 1, 0.8], [{}, 1, 0.8], [{ trees: 5 }, 1, 0.9], [{ pattern: 'sides' }, 1, 1]);
  assert.equal(all.tree.length, 3); assert.ok(find(all, 'tree', all.tree[1]));
  assert.deepEqual(view(all).models.map((m) => m.n), [1, 2]); assert.equal(view(all).others.length, 1);
  assert.deepEqual(view(all, { pattern: 'sides' }).models.map((m) => [m.n, m.best]), [[3, true]]);
  assert.notEqual(taskOf('tree', { pattern: 'sides' }), taskOf('tree', { pattern: 'ring' }));
  all = drop(all, 'tree', 2); assert.equal(find(all, 'tree', { settings: { ...BY_KEY.tree.defaults, trees: 5 }, seed: 1, steps: 7 }), null);
  all = keep(all, 'tree', { ...all.tree[0], seed: 9 }, BY_KEY.tree.defaults); assert.equal(all.tree[all.tree.length - 1].n, 4);
  assert.equal(viewOf(undefined, 'tree', BY_KEY.tree.defaults, BY_KEY.tree.defaults).best, null);
});

test('only so many are kept: the best one and the standard ones stay', () => {
  const all = kept([{}, 1, 0.8], [{ trees: 5 }, 1, 0.99], ...Array.from({ length: MOST + 5 }, (_, k) => [{ trees: 25 }, k + 2, 0.7]));
  assert.equal(all.tree.length, MOST); assert.deepEqual(all.tree.slice(0, 2).map((m) => m.n), [1, 2]);
});

const main = { key: 'v', better: 'high' }, went = (list) => shapeOf(list.map((v) => ({ v })), main);
test('the course of a training: still rising, at rest, restless, or broken', () => {
  const rise = Array.from({ length: 40 }, (_, i) => i / 40), rest = rise.map((v) => 1 - Math.exp(-v * 12)), jump = rest.map((v, i) => v + (i % 2 ? 0.15 : -0.15));
  assert.ok(went(rise).rising > 0.06); assert.ok(went(rest).rising < 0.02 && went(rest).shaky < 0.01); assert.ok(went(jump).shaky > 0.05);
  assert.ok(went([0.5, 0.5, 0.4, 0.5, 0.45, 0.4]).broken); assert.ok(went([0, 1, 2, 3, NaN, 5]).broken); assert.equal(went([1, 2]), null);
  assert.ok(shapeOf(rise.map((v) => ({ v: 0, loss: 1 - v })), main).rising > 0.06); // the error moves before the accuracy does
});

const advise = (key, change, seed = 1, best, standard) => { const run = train(key, change, seed); return adviceOf(key, { settings: run.settings, result: examine(key, run.sim), shape: shapeOf(run.marks, BY_KEY[key].measures.find((m) => m.main)) }, best, standard); };
const first = (...given) => { const [a] = advise(...given); return a && [a.issue, a.change]; };
test('real trainings that went wrong get the advice that fits', () => {
  assert.deepEqual(first('line', { rate: 0.7 }), ['The learning rate is too high', { rate: 0.3 }]);
  assert.deepEqual(first('line', { rate: 0.003 }), ['It was still learning when it stopped', { steps: 200 }]);
  assert.deepEqual(first('line', { model: 'average' }), ['The model is too simple', { model: 'neuron' }]);
  assert.deepEqual(first('mood', {}), ['The model is too simple', { model: 'pairs' }]);
  assert.deepEqual(first('tree', { questions: 1 }), ['Too few questions', { questions: 7 }]);
  assert.deepEqual(first('clusters', { k: 2 }), ['Too few centres', { k: 4, start: 'spread' }]);
  assert.deepEqual(first('rag', {}), ['It answers without a source', { honest: 'yes' }]);
  assert.deepEqual(first('agent', {}), ['It forgets', { memory: 3 }]);
  assert.deepEqual(first('squeeze', {}), ['The model may be too small', { code: 4 }]);
  assert.ok(advise('boundary', { units: 2, pattern: 'ring' }).some((a) => a.change && a.change.units === 3));
  assert.deepEqual(advise('attention', {}), []);
});

test('following the first advice helps far more often than it does harm', { timeout: 60000 }, () => {
  let better = 0, worse = 0;
  for (const [key, change] of [['line', { rate: 0.003 }], ['line', { rate: 0.7 }], ['line', { houses: 3 }], ['boundary', { steps: 150, rate: 0.01 }], ['boundary', { units: 2 }], ['flowers', { rate: 0.003 }], ['flowers', { inputs: 'sepals' }], ['mood', { rate: 0.1 }], ['attention', { rate: 0.001 }], ['attention', { steps: 75 }], ['meanings', { size: 1 }], ['meanings', { steps: 150 }], ['tree', { questions: 3 }], ['clusters', { k: 6 }], ['maze', { patience: 0.5, maze: 'winding' }]]) {
    const run = train(key, change, 3), had = examine(key, run.sim), [a] = adviceOf(key, { settings: run.settings, result: had, shape: shapeOf(run.marks, BY_KEY[key].measures.find((m) => m.main)) });
    if (!a || !a.change) continue;
    const how = compare(key, examine(key, train(key, { ...run.settings, ...a.change }, 3).sim), had); if (how > 0) better++; if (how < 0) worse++;
  }
  assert.ok(better >= 10 && worse <= 1, `better ${better}, worse ${worse}`);
});

test('the best model so far is the first thing to learn from', () => {
  const d = BY_KEY.boundary.defaults, result = { accuracy: 0.8, error: 0.5, n: 1000, own: 0.8 }, best = { accuracy: 0.99, error: 0.1, n: 1000, own: 0.99, settings: d }, of = (settings, b = best, s = null) => adviceOf('boundary', { settings: { ...d, ...settings }, result, shape: null }, b, s);
  assert.equal(of({ rate: 0.3 })[0].issue, '"learning rate" made it worse'); assert.deepEqual(of({ rate: 0.3 })[0].change, { rate: 0.03 });
  assert.equal(of({ rate: 0.3, units: 2 })[0].issue, 'Several things changed at once'); assert.match(of({ rate: 0.3, units: 2 })[0].why, /another "units", "learning rate"/);
  assert.equal(of({ rate: 0.3 }, null, d)[0].issue, 'There is nothing to compare with yet'); assert.deepEqual(of({}, null, d), []);
  const heart = adviceOf('boundary', { settings: d, result: { ...result, own: 0.99 }, shape: { rising: 0, shaky: 0, broken: false } }); assert.ok(heart.some((a) => a.change === null && /by heart/.test(a.issue)));
  const restless = adviceOf('boundary', { settings: { ...d, batch: 1 }, result: { ...result, accuracy: 0.97 }, shape: { rising: 0, shaky: 0.2, broken: false } }); assert.deepEqual(restless.map((a) => a.change), [{ batch: 4 }, { rate: 0.01 }]);
  const careful = adviceOf('digits', { settings: { ...standardOf('digits'), rate: 0.003 }, result, shape: { rising: 0, shaky: 1, broken: true } }); assert.deepEqual(careful[0].change, { rate: 0.01 });
});

test('the settings of all lessons can be named and moved', () => {
  assert.equal(next('digits', standardOf('digits'), 'batch', 1), 64); assert.equal(next('river', standardOf('river'), 'rate', 1), 0.03); assert.equal(next('line', BY_KEY.line.defaults, 'batch', 1), undefined);
  assert.equal(next('line', { rate: 5 }, 'rate', 1), undefined); assert.equal(valuesOf('line', 'nothing'), undefined); assert.equal(next('line', {}, 'nothing', 1), undefined);
  assert.equal(nameOf('digits', 'batch'), 'batch size'); assert.equal(nameOf('river', 'else'), 'else');
  for (const key of ['hanoi', 'digits', 'chess', 'letters', 'nextword', 'diffusion', 'flowers', 'tokens']) assert.ok(Array.isArray(adviceOf(key, { settings: { ...standardOf(key), model: 'dense' }, result: { accuracy: 0.5, error: 1, n: 100, own: null }, shape: null })), key);
});
