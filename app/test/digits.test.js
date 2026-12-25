const test = require('node:test');
const assert = require('node:assert');
const data = require('../core/digits-data.json');
const { MODELS, Conv, Dense, Nearest, loadDigits, shift, accuracy, best, seededRandom } = require('../core/digits');

const examples = loadDigits(data, (text) => Buffer.from(text, 'base64'));
const train = examples.slice(0, 1200), unseen = examples.slice(1200, 1500);

test('the digit pictures load: 1600 of them, every digit present, ink between 0 and 1', () => {
  assert.equal(examples.length, 1600);
  const counts = Array(10).fill(0);
  for (const { x, label } of examples) {
    counts[label]++;
    assert.equal(x.length, 64);
    assert.ok(x.every((v) => v >= 0 && v <= 1));
  }
  assert.ok(counts.every((n) => n > 120), counts.join(' '));
});

test('shift moves a picture by whole pixels and drops what leaves the frame', () => {
  const x = new Float32Array(64);
  x[0] = 1; x[7] = 0.5; // top-left and top-right corners
  const moved = shift(x, 1, 2);
  assert.equal(moved[2 * 8 + 1], 1);
  assert.equal(moved.reduce((a, b) => a + b), 1); // the top-right pixel fell off the edge
});

// One correction from one picture at rate 1 changes each weight by minus its gradient.
// Compare that with the slope of the loss measured by nudging the weight.
for (const [name, make] of [['convolutional', () => new Conv(seededRandom(4), 3)], ['dense', () => new Dense(seededRandom(4), 5)]]) {
  test(`${name} network: backpropagation matches the measured slope of the loss`, () => {
    const example = train[3], loss = (m) => -Math.log(m.forward(example.x).p[example.label]);
    const before = make(), after = make();
    after.learn([example], 1);
    let checked = 0, close = 0;
    before.weights().forEach((w, k) => {
      for (let i = 0; i < w.length; i += 3) {
        const up = make(), down = make();
        up.weights()[k][i] += 0.01; down.weights()[k][i] -= 0.01;
        const slope = (loss(up) - loss(down)) / 0.02, mine = w[i] - after.weights()[k][i];
        checked++;
        if (Math.abs(slope - mine) < 0.01 + 0.05 * Math.abs(slope)) close++;
      }
    });
    // A nudge can flip which pixel a pooling block keeps, so allow a few misses.
    assert.ok(close >= checked * 0.97, `${close} of ${checked} weights matched`);
  });
}

test('nearest example: recalls what it kept, stops at its limit, and can be rewound', () => {
  const memory = new Nearest(5);
  assert.equal(memory.forward(train[0].x).match, null);
  memory.learn(train.slice(0, 3));
  assert.equal(best(memory.forward(train[1].x).p), train[1].label);
  const earlier = memory.save();
  memory.learn(train.slice(0, 20));
  assert.equal(memory.kept.length, 5);
  assert.equal(memory.at(earlier).kept.length, 3);
});

test('every model learns to read digits it has never seen, and can be looked back at', () => {
  for (const [key, model] of Object.entries(MODELS)) {
    const random = seededRandom(1), m = model.create(random);
    const start = m.save(), startScore = accuracy(m, unseen);
    for (let step = 0; step < 300; step++) m.learn(Array.from({ length: 16 }, () => train[Math.floor(random() * train.length)]), 0.1);
    assert.ok(accuracy(m, unseen) > 0.85, `${key}: ${accuracy(m, unseen)}`);
    assert.equal(accuracy(m.at(start), unseen), startScore, `${key} rewinds to its untrained self`);
    assert.ok(m.size() > 0);
  }
});
