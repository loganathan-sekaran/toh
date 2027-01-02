// The same question as measure-room.js for the lessons with screens of their own: the digits and the two puzzles.
//   node scripts/measure-room-own.js digits | hanoi | river
const VALUES = require('../setting-values');
const { Learner } = require('../core/learner');
const { MODELS } = require('../core/models');
const { GAMES } = require('../games');

const key = process.argv[2];
if (key === 'digits') {
  const D = require('../core/digits'), all = D.loadDigits(require('../core/digits-data.json'), (t) => Buffer.from(t, 'base64')), train = all.slice(0, 1200), unseen = all.slice(1200, 1500);
  const run = ({ model, rate, examples, moved }) => {
    const random = D.seededRandom(1), net = D.MODELS[model].create(random);
    for (let s = 0; s < 600; s++) net.learn(Array.from({ length: 16 }, () => { const e = train[Math.floor(random() * examples)]; return moved ? { x: D.shift(e.x, Math.floor(random() * 3) - 1, Math.floor(random() * 3) - 1), label: e.label } : e; }), rate);
    return D.accuracy(net, unseen);
  };
  const rows = ['conv', 'dense'].flatMap((model) => VALUES.digits.rate.flatMap((rate) => [300, 1200].flatMap((examples) => [false, true].map((moved) => ({ model, rate, examples, moved }))))).concat([{ model: 'nearest', rate: 0.1, examples: 1200, moved: false }]).map((s) => [run(s), s]);
  console.log('standard', run({ model: 'conv', rate: 0.1, examples: 1200, moved: false }));
  for (const [v, s] of rows.sort((a, b) => b[0] - a[0]).slice(0, 12)) console.log(v.toFixed(4), JSON.stringify(s));
} else {
  const game = GAMES[key], base = { model: 'reader', rate: 0.01, curiosity: 0.1, practiceMoves: 120, notes: 16 };
  const run = (change, seed) => {
    const s = { ...base, ...change }, learner = new Learner(game.puzzle, { ...s, seed, createNetwork: (p, random) => MODELS[s.model].create(p, random, s) });
    let at = 0, n = 0;
    while (at < game.sizes.length && n < 300) { n++; if (learner.round(game.sizes[at]).mastered) at++; }
    return at < game.sizes.length ? 999 : n;
  };
  const seeds = [7, 1, 2, 3, 4];
  console.log('standard', seeds.map((s) => run({}, s)).join(' '));
  const changes = Object.entries(VALUES.puzzles).flatMap(([k, list]) => list.map((v) => ({ [k]: v }))).concat([{ model: 'dense' }, { model: 'table' }, { practiceMoves: 480, curiosity: 0.3 }, { practiceMoves: 480, rate: 0.03 }, { practiceMoves: 240, rate: 0.03 }, { practiceMoves: 480, rate: 0.03, notes: 24 }]);
  for (const change of changes) console.log(JSON.stringify(change), seeds.map((s) => run(change, s)).join(' '));
}
