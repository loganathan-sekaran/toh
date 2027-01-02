// A training can go back to any of its steps and comes out the same again: see core/rewind.js.
const test = require('node:test');
const assert = require('node:assert/strict');
const { Rewind, load, save } = require('../core/rewind');
const { BY_KEY } = require('../lessons');

// Slow ones with fewer steps: what matters is that going back and forth changes nothing.
const FEW = { chess: 12, gan: 60, diffusion: 60, squeeze: 60, nextword: 60, letters: 60 };
test('every model: back to any step, and on from there, always gives what it gave the first time', { timeout: 120000 }, () => {
  for (const [key, lesson] of Object.entries(BY_KEY)) {
    const sim = lesson.create(lesson.defaults, 1), past = new Rewind(sim, lesson.steps), seen = [JSON.stringify(sim.scores())], most = FEW[key] || lesson.steps;
    while (sim.steps < most && !sim.finished) { sim.step(); past.note(); seen[sim.steps] = JSON.stringify(sim.scores()); }
    const end = sim.steps, done = !!sim.finished;
    for (const step of [end - 1, 0, end >> 1, end, 3, 2]) { past.go(step); assert.equal(sim.steps, step, key); assert.equal(JSON.stringify(sim.scores()), seen[step], `${key}, step ${step}`); }
    while (sim.steps < end) sim.step();
    assert.equal(JSON.stringify(sim.scores()), seen[end], `${key}, to the end once more`);
    assert.equal(!!sim.finished, done, key);
  }
});

test('it goes no further than the training has come, and not before its start', () => {
  const sim = BY_KEY.line.create(BY_KEY.line.defaults, 1), past = new Rewind(sim, 100);
  for (let k = 0; k < 5; k++) { sim.step(); past.note(); }
  past.go(40); assert.equal(sim.steps, 5);
  past.go(-3); assert.equal(sim.steps, 0);
  // from a step that is called the newest, nothing later can be reached
  past.go(2); past.note(true); past.go(5); assert.equal(sim.steps, 2);
});

test('a very long training does not save ever more models', () => {
  const sim = BY_KEY.line.create(BY_KEY.line.defaults, 1), past = new Rewind(sim, 100);
  for (let k = 0; k < 1000; k++) { sim.step(); past.note(); }
  assert.ok(past.saved.size <= 161 && past.saved.size > 40, `${past.saved.size}`);
  past.go(777); assert.equal(sim.steps, 777);
});

test('what belongs to the learner stays: a note that was added is not lost on the way back', () => {
  const sim = BY_KEY.rag.create(BY_KEY.rag.defaults, 1), past = new Rewind(sim, 12);
  sim.step(); past.note(); sim.add('My cat is called Pixel.');
  past.go(0);
  assert.ok(sim.notes.includes('My cat is called Pixel.'));
  assert.equal(sim.log.length, 0);
});

test('a saved model is a copy: training on does not change it, and maps, sets and missing things come back too', () => {
  const sim = { steps: 0, w: new Float64Array([1]), names: new Map([['a', 1]]), some: new Set([1]), deep: { list: [{ x: 1 }] }, round: 5, step() {} }, kept = save(sim);
  sim.w[0] = 9; sim.names.set('b', 2); sim.some.add(2); sim.deep = null; sim.extra = 1; sim.known = {};
  load(sim, kept);
  assert.deepEqual([sim.w[0], sim.names.size, sim.some.size, sim.deep.list[0].x, sim.extra, sim.round, sim.known], [1, 1, 1, 1, undefined, null, undefined]);
});
