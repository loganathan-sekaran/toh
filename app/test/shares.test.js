// How the examples of one correction come together in one weight: see core/shares.js.
const test = require('node:test');
const assert = require('node:assert/strict');
const { KINDS, kindOf, open, toldOf, written } = require('../core/shares');
const { BY_KEY } = require('../lessons');
const { MODELS, seededRandom } = require('../core/digits');
const { ALL } = require('../core/digit-pictures');

test('every model that learns from several examples at once tells their shares, and learns the same whether it tells them or not', { timeout: 60000 }, () => {
  for (const key of Object.keys(KINDS).filter((k) => k !== 'digits')) {
    const { create, defaults } = BY_KEY[key], quiet = create(defaults, 1), watched = create(defaults, 1);
    watched.slow = true;
    for (let k = 0; k < 3; k++) {
      quiet.step(); watched.step();
      const told = toldOf(watched), sum = told.shares.reduce((a, b) => a + b, 0);
      assert.ok(told.shares.length >= 8, key);
      assert.ok(Math.abs(sum / told.by - told.average) < 1e-9, `${key}: the average is that of the shares`);
      assert.ok((told.before - told.after) * told.average > 0 || k > 0, `${key}: the weight moves against it`);
    }
    assert.equal(toldOf(quiet), null);
    assert.deepEqual(watched.scores(), quiet.scores(), key);
  }
});

test('plain gradient descent moves the weight by the learning rate times that average', () => {
  for (const kind of ['conv', 'dense']) {
    const model = MODELS[kind].create(seededRandom(1)); model.learn(ALL.slice(0, 16), 0.1, true);
    const { before, after, average, shares } = model.told;
    assert.equal(shares.length, 16);
    assert.ok(Math.abs(before - 0.1 * average - after) < 1e-5, kind);
    model.learn(ALL.slice(0, 16), 0.1); assert.equal(model.told, null);
  }
});

test('what is written can be worked out again', () => {
  for (const key of Object.keys(KINDS).filter((k) => k !== 'digits')) {
    const { create, defaults } = BY_KEY[key], sim = create(defaults, 2); sim.slow = true; sim.step();
    const told = toldOf(sim), { parts, total, average } = written(told), unit = 10 ** -(average.split('.')[1].length);
    assert.ok(Math.abs(parts.reduce((a, b) => a + Number(b), 0) - total) < unit / 2, key);
    assert.ok(Math.abs(total / told.by - average) <= unit / 2 + 1e-9, key);
    assert.ok(Math.abs(average - told.average) <= 1.5 * unit, `${key}: ${average}, really ${told.average}`);
  }
  assert.deepEqual(written({ shares: [-0.001, 0.001], by: 2, average: 0 }).parts, ['-0.0010', '0.0010']);
  assert.deepEqual(kindOf('none'), { one: 'example', many: 'examples', way: 'adam' });
  assert.equal(open(true, [1]).close([1], { rate: 1, by: 1 }), null);
});
