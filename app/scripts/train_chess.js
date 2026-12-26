// Trains the stronger chess player that comes with the app, by the same learner the phone runs,
// only for far longer. It knows nothing but the rules and the results of its own games.
//
//     node scripts/train_chess.js SEED GAMES OUT.json
//
// Writes the numbers it has after each stage: for the six kinds of piece, a number for each of the
// 64 squares, in thousandths. The app has seed 1 after 1000, 5000 and 40000 games in
// core/chess-trained.json. That took about four minutes on a computer.
const fs = require('fs');
const { ChessLearner } = require('../core/chess-learner');

const [seed, games, out] = [Number(process.argv[2] || 1), Number(process.argv[3] || 40000), process.argv[4] || 'chess.json'];
const packed = (w) => { const out = []; for (let k = 1; k <= 6; k++) for (let sq = 0; sq < 120; sq++) if (!(sq & 0x88)) out.push(Math.round(w[(k << 7) | sq] * 1000)); return out; };
const learner = new ChessLearner({ model: 'places', rate: 0.004, curiosity: 0.12, keep: 300000, study: 1500 }, seed), stages = {};
for (let i = 1; i <= games; i++) {
  learner.settings.rate = 0.004 * 0.1 ** (i / games); // big steps first, small ones later
  learner.step();
  if (i % 1000 === 0) console.log(i, learner.pieces().map((v) => v.toFixed(2)).join(' '), JSON.stringify(learner.scores()));
  if ([1000, 5000, 20000].includes(i) || i === games) { stages[i] = packed(learner.w); fs.writeFileSync(out, JSON.stringify(stages)); }
}
