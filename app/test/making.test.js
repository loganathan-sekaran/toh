// The lessons about making new things: the model that takes noise away really learns, and what the lessons say is so.
const test = require('node:test');
const assert = require('node:assert/strict');
const { Diffusion, kept } = require('../core/diffusion');
const { Gan, SHAPES } = require('../core/gan');
const lesson = require('../lessons/diffusion');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const { CLASSES } = require('../classes');
const { ageOf } = require('../classes/stages');
const { wayFor } = require('../path');
const { labsOf } = require('../labs');

const trained = (settings, steps, seed = 1) => { const sim = new Diffusion({ ...lesson.defaults, ...settings }, seed); while (sim.steps < steps) sim.step(); return sim; };

test('from noise to picture: the new dots move onto the shape, for every shape', () => {
  for (const shape of Object.keys(SHAPES)) {
    const before = trained({ shape }, 0).scores(), after = trained({ shape }, 500).scores();
    assert.ok(after.fits > 0.4 && after.fits > before.fits + 0.2 && after.apart < before.apart, `${shape} ${JSON.stringify([before, after])}`);
  }
});

test('one single turn from noise fails, as the lesson says, and the same noise gives the same picture', () => {
  const one = trained({ turns: 1 }, 500), many = trained({ turns: 10 }, 500);
  assert.ok(one.scores().fits < 0.2 && many.scores().fits > 0.5);
  assert.equal(lesson.diagnose(one.scores(), one.settings, one).name, 'All in one leap');
  assert.deepEqual(many.made(), trained({ turns: 10 }, 500).made());
  assert.notDeepEqual(many.made(), trained({ turns: 10 }, 500, 2).made());
});

test('the way of the dots has every turn, begins in the noise and is made again after a correction', () => {
  const sim = trained({ turns: 3 }, 5), way = sim.way();
  assert.equal(way.length, 4);
  assert.equal(sim.way(), way); // not worked out twice for one picture
  sim.step();
  assert.notEqual(sim.way(), way);
  assert.deepEqual(sim.way()[0], way[0]); // the noise at the start stays
  assert.ok(kept(0) === 1 && kept(1) < 0.05 && kept(0.5) > kept(0.6));
});

test('the diagnoses of the lesson fit what is seen', () => {
  const at = (settings, steps, now) => lesson.diagnose({ fits: 0.3, covered: 0.5, apart: 0.3, ...now }, { ...lesson.defaults, ...settings }, { steps }).name;
  assert.equal(at({}, 0), 'Not started yet');
  assert.equal(at({}, 700, { fits: 0.8, covered: 0.9 }), 'A good maker');
  assert.equal(at({ rate: 0.0003 }, 700), 'Learning slowly');
  assert.equal(at({}, 100), 'Still blurry');
});

test('the forger can copy the new shapes too, better than at the start', () => {
  for (const shape of ['moons', 'heart', 'spiral']) {
    const sim = new Gan({ shape, rate: 0.003, balance: 1 }, 1), before = sim.scores();
    for (let k = 0; k < 400; k++) sim.step();
    assert.ok(sim.scores().apart < before.apart, shape);
    for (const [x, y] of sim.real) assert.ok(Math.abs(x) < 1 && Math.abs(y) < 1, `${shape} fits into the picture`);
  }
});

test('the section has five lessons in their order, and children get those that have words for them', () => {
  const at = (grade) => wayFor({ grade }).lessons.filter((l) => l.level === 5).map((l) => l.key);
  assert.deepEqual(at('none'), ['gan', 'diffusion', 'wordpics', 'sounds', 'madeup']);
  for (const grade of CLASSES) {
    const keys = at(grade), age = ageOf(grade);
    assert.equal(keys.includes('madeup'), age >= 8, grade);
    assert.equal(keys.includes('wordpics') && keys.includes('sounds'), age >= 9, grade);
    assert.equal(keys.includes('diffusion'), age >= 11, grade);
  }
  for (const key of ['wordpics', 'sounds', 'madeup']) assert.deepEqual(labsOf(key).map((lab) => !!lab.hard), [false, false, false, true], key);
});

test('the sums in the deeper ideas are right', () => {
  const answer = (key, idea) => PRACTICE[key].find((x) => x.idea === idea).options.find((o) => o.right).text;
  assert.equal(answer('wordpics@9', 'Guidance in numbers'), String(4 + 3 * (6 - 4)));
  assert.equal(answer('wordpics@11', 'How alike two lists are'), String((3 * 4 + 4 * 3) / (Math.hypot(3, 4) * Math.hypot(4, 3))));
  assert.equal(answer('sounds@9', 'How many numbers a song has'), (8000 * 30).toLocaleString('en-US'));
  assert.equal(answer('madeup@9', 'When most pictures are real'), `${(100 * 10) / (10 + 90)}%`);
  assert.equal(answer('madeup@11', 'A hidden mark in a text'), String((70 - 50) / 5));
  assert.equal(answer('diffusion@9', 'How much noise is mixed in'), String(Math.sqrt(1 - 0.6 ** 2)));
  assert.match(CONCEPTS['madeup@9'].map((i) => i.say).join(' '), /finds ninety.*forty five of the nine hundred/);
});
