// Measures how one setting affects the Hanoi learner. The numbers in design-notes.js
// come from this script.
//
//   node scripts/measure-hanoi.js '{"notes":6}'          16 runs, stop at 200 attempts
//   node scripts/measure-hanoi.js '{"rate":0.03}' 40     40 runs
const { Learner } = require('../core/learner');
const { hanoi, fewestMoves } = require('../core/hanoi');

const settings = JSON.parse(process.argv[2] || '{}'), runs = Number(process.argv[3]) || 16, LIMIT = 200;
const results = [];
for (let seed = 1; seed <= runs; seed++) {
  const learner = new Learner(hanoi, { seed, ...settings });
  let size = 1, attempts = 0;
  while (size <= 8 && attempts < LIMIT) { attempts++; if (learner.round(size).mastered) size++; }
  let right = 0; // best move chosen in random positions with 50 discs, a size nobody practised
  for (let i = 0; i < 200; i++) {
    const position = hanoi.scramble(50, learner.random), next = hanoi.play(position, learner.network.ranked(position)[0]);
    if (hanoi.isSolved(position) || (next && fewestMoves(next) === fewestMoves(position) - 1)) right++;
  }
  results.push({ finished: size > 8, stuckOn: size, attempts, practice: learner.totalMoves, perfectAt50: right === 200 });
}
const done = results.filter((r) => r.finished), middle = (list) => list.sort((a, b) => a - b)[list.length >> 1];
console.log(JSON.stringify({
  settings, runs, finished: done.length, perfectAt50Discs: done.filter((r) => r.perfectAt50).length,
  medianAttempts: done.length ? middle(done.map((r) => r.attempts)) : null,
  medianPracticeMoves: done.length ? middle(done.map((r) => r.practice)) : null,
  stuckOnDiscs: results.filter((r) => !r.finished).map((r) => r.stuckOn).join(' '),
}));
