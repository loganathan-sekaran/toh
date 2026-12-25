// Measures how many attempts each model needs to learn the river crossing. The numbers in
// design-notes.js come from this script.   node scripts/measure-river.js
const { Learner } = require('../core/learner');
const { MODELS } = require('../core/models');
const { river } = require('../core/river');

const RUNS = 20, LIMIT = 300;
for (const [key, model] of Object.entries(MODELS)) {
  const attempts = [];
  for (let seed = 1; seed <= RUNS; seed++) {
    const learner = new Learner(river, { seed, createNetwork: (p, random) => model.create(p, random, { notes: 16 }) });
    let count = 0, result;
    do { result = learner.round(4); count++; } while (!result.mastered && count < LIMIT);
    attempts.push(result.mastered ? count : Infinity);
  }
  attempts.sort((a, b) => a - b);
  console.log(`${model.name}: median ${attempts[RUNS >> 1]}, from ${attempts[0]} to ${attempts[RUNS - 1]}  (${attempts.join(' ')})`);
}
