const test = require('node:test');
const assert = require('node:assert');
const data = require('../core/digits-data.json');
const { MODELS, Conv, Dense, Nearest, loadDigits, shift, accuracy, evaluate, best, seededRandom } = require('../core/digits');
const { diagnose, puzzleVerdict } = require('../core/verdicts');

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

test('the packed pictures unpack in the right order', () => {
  // The first picture is a 6. Its first and third rows, in ink levels 0 to 15.
  assert.equal(examples[0].label, 6);
  const levels = (from) => Array.from(examples[0].x.slice(from, from + 8), (v) => Math.round(v * 15));
  assert.deepEqual(levels(0), [0, 0, 1, 13, 7, 0, 0, 0]);
  assert.deepEqual(levels(16), [0, 0, 13, 5, 0, 0, 0, 0]);
});

// One correction from one picture at rate 1 changes each weight by minus its gradient.
// Compare that with the slope of the loss measured by nudging the weight. Biases start
// away from zero here, so that a missing bias gradient cannot hide.
const withBiases = (m) => { const random = seededRandom(9); m.weights().forEach((w, k) => { if (k % 2) for (let i = 0; i < w.length; i++) w[i] = random() - 0.3; }); return m; };
for (const [name, make] of [['convolutional', () => withBiases(new Conv(seededRandom(4), 3))], ['dense', () => withBiases(new Dense(seededRandom(4), 5))]]) {
  test(`${name} network: backpropagation matches the measured slope of the loss`, () => {
    const example = train[3], loss = (m) => -Math.log(m.forward(example.x).p[example.label]);
    const before = make(), after = make();
    after.learn([example], 1);
    before.weights().forEach((w, k) => {
      let close = 0, moving = 0;
      for (let i = 0; i < w.length; i++) {
        const up = make(), down = make();
        up.weights()[k][i] += 0.01; down.weights()[k][i] -= 0.01;
        const slope = (loss(up) - loss(down)) / 0.02, mine = w[i] - after.weights()[k][i];
        if (Math.abs(slope - mine) < 0.004 + 0.03 * Math.abs(slope)) close++;
        if (Math.abs(slope) > 0.004) moving++;
      }
      // A nudge can flip which pixel a pooling block keeps, so allow a few misses.
      assert.ok(close >= w.length * 0.9, `weights ${k}: ${close} of ${w.length} matched`);
      assert.ok(moving > 0, `weights ${k}: nothing to check`);
    });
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

test('the report agrees with itself, and the diagnosis reads the scores as a practitioner would', () => {
  const random = seededRandom(2), m = new Conv(random);
  for (let step = 0; step < 200; step++) m.learn(Array.from({ length: 16 }, () => train[Math.floor(random() * train.length)]), 0.1);
  const report = evaluate(m, unseen);
  assert.equal(report.accuracy, accuracy(m, unseen));
  assert.equal(report.confusion.flat().reduce((a, b) => a + b), unseen.length); // every picture is counted once
  assert.equal(report.confusion.reduce((n, row, digit) => n + row[digit], 0), Math.round(report.accuracy * unseen.length)); // the diagonal is the right answers
  assert.ok(report.loss > 0 && report.loss < evaluate(new Conv(seededRandom(2)), unseen).loss, 'training lowers the error');
});

test('the digits diagnosis reads the scores as a practitioner would, and its advice fits the settings', () => {
  assert.equal(diagnose({ training: 0.4, unseen: 0.4, moved: 0.2 }).name, 'Not learned yet');
  assert.equal(diagnose({ training: 0.95, unseen: 0.94, moved: 0.9 }).name, 'Healthy');
  assert.equal(diagnose({ training: 0.95, unseen: 0.94, moved: 0.5 }).name, 'Easily thrown');
  assert.equal(diagnose({ training: 1, unseen: 0.92, moved: 0.9 }).name, 'Overfitting');
  // the measured 100-picture case: memorising is reported even though position is a problem too
  assert.equal(diagnose({ training: 1, unseen: 0.92, moved: 0.4 }).name, 'Overfitting, and easily thrown');
  assert.equal(diagnose({ training: 0.97, unseen: 0.93, moved: 0.9 }).name, 'Healthy'); // a 4 point gap is within noise
  // never advise what is already on, or more pictures than there are
  assert.ok(!diagnose({ training: 0.95, unseen: 0.94, moved: 0.5 }, { moved: true }).text.includes('Turn on'));
  assert.ok(diagnose({ training: 0.95, unseen: 0.94, moved: 0.5 }, { moved: false }).text.includes('Turn on moved copies'));
  assert.ok(!diagnose({ training: 1, unseen: 0.9, moved: 0.9 }, { examples: 1200 }).text.includes('more pictures to learn from'));
  assert.ok(diagnose({ training: 1, unseen: 0.6, moved: 0.6 }, { examples: 20 }).text.includes('more pictures'));
});

test('the puzzle verdict puts how the run ended first, and explains a stuck model truthfully', () => {
  const attempt = (size, solved, mastered = false) => ({ size, solved, mastered, outcome: solved ? 'best' : 'circles' });
  const label = (n) => `${n} discs`;
  // a lookup table finishes the river crossing in 2 attempts: that is finished, not "just starting"
  assert.equal(puzzleVerdict({ history: [attempt(4, false), attempt(4, true, true)], done: true, model: 'table', sizeLabel: label }).name, 'Finished');
  assert.equal(puzzleVerdict({ history: [attempt(1, false)], model: 'reader', sizeLabel: label }).name, 'Just starting');
  const long = Array.from({ length: 45 }, () => attempt(6, false));
  const stuck = puzzleVerdict({ history: long, model: 'table', sizeLabel: label });
  assert.equal(stuck.name, 'Stuck');
  assert.ok(stuck.text.includes('45 attempts on 6 discs') && !stuck.text.includes('learning rate'), stuck.text);
  assert.ok(puzzleVerdict({ history: long, model: 'reader', sizeLabel: label }).text.includes('learning rate'));
  const mixed = [attempt(1, true, true), attempt(2, false), attempt(2, true), attempt(2, false)];
  const learning = puzzleVerdict({ history: mixed, model: 'reader', sizeLabel: label });
  assert.equal(learning.name, 'Learning');
  assert.ok(learning.text.includes('2 of its last 4'), learning.text);
});
