// Measures how each choice affects the digits models. The numbers in design-notes.js come
// from this script. Each line is the lowest and highest score of 5 runs, in percent.
//
//   node scripts/measure-digits.js
const data = require('../core/digits-data.json');
const { Conv, Dense, Nearest, loadDigits, shift, accuracy, seededRandom } = require('../core/digits');

const all = loadDigits(data, (text) => Buffer.from(text, 'base64'));
const train = all.slice(0, 1200), unseen = all.slice(1200, 1500), moved = unseen.map((e) => ({ x: shift(e.x, 1, 0), label: e.label }));

function measure(make, { rate = 0.1, examples = 1200, batch = 16, steps = 600, nudge = false } = {}, runs = 5) {
  const scores = { unseen: [], moved: [], training: [] };
  let size = 0;
  for (let seed = 1; seed <= runs; seed++) {
    const random = seededRandom(seed), model = make(random);
    for (let step = 0; step < steps; step++) {
      model.learn(Array.from({ length: batch }, () => {
        const e = train[Math.floor(random() * examples)];
        return nudge ? { x: shift(e.x, Math.floor(random() * 3) - 1, Math.floor(random() * 3) - 1), label: e.label } : e;
      }), rate);
    }
    scores.unseen.push(accuracy(model, unseen));
    scores.moved.push(accuracy(model, moved));
    scores.training.push(accuracy(model, train.slice(0, examples)));
    size = model.size();
  }
  const range = (list) => `${Math.round(100 * Math.min(...list))}-${Math.round(100 * Math.max(...list))}`;
  return `unseen ${range(scores.unseen)}  moved ${range(scores.moved)}  training ${range(scores.training)}  numbers kept ${size}`;
}

const conv = (filters) => (random) => new Conv(random, filters), dense = (hidden) => (random) => new Dense(random, hidden);
for (const filters of [1, 2, 3, 6, 12]) console.log(`conv, ${filters} filters:`, measure(conv(filters)));
for (const hidden of [4, 8, 24, 64]) console.log(`dense, ${hidden} hidden units:`, measure(dense(hidden)));
for (const rate of [0.003, 0.01, 0.03, 0.1, 0.3, 1]) console.log(`conv, learning rate ${rate}:`, measure(conv(6), { rate }));
for (const batch of [1, 4, 16, 64]) console.log(`conv, ${batch} pictures per correction:`, measure(conv(6), { batch }));
for (const steps of [100, 300, 600, 2000]) console.log(`conv, ${steps} corrections:`, measure(conv(6), { steps }));
for (const examples of [20, 50, 100, 300, 1200]) console.log(`conv, ${examples} pictures to learn from:`, measure(conv(6), { examples }));
console.log('conv, nudged pictures, 600 corrections:', measure(conv(6), { nudge: true }));
console.log('conv, nudged pictures, 2000 corrections:', measure(conv(6), { nudge: true, steps: 2000 }));
console.log('dense (24), plain:', measure(dense(24)));
console.log('nearest example, plain:', measure(() => new Nearest()));
console.log('nearest example, nudged pictures, 2000 corrections:', measure(() => new Nearest(), { nudge: true, steps: 2000 }, 3));
