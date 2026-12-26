const test = require('node:test');
const assert = require('node:assert');
const { Chess, BLACK, WHITE, QUEEN, read, squareOf, nameOf } = require('../core/chess');

const count = (game, depth) => {
  if (depth === 0) return 1;
  let n = 0;
  for (const m of game.pseudo(false)) { if (!game.play(m)) continue; n += count(game, depth - 1); game.back(); }
  return n;
};
const find = (game, name) => game.moves().find((m) => { const { from, to, into } = read(m); return nameOf(from) + nameOf(to) === name.slice(0, 4) && (!into || into === QUEEN); });
const go = (game, ...names) => { for (const name of names) { const m = find(game, name); assert.ok(m !== undefined, name); assert.ok(game.play(m)); } return game; };

// The numbers of positions after so many moves are known for these positions, and any mistake in
// a rule changes them. See chessprogramming.org/Perft_Results.
test('the rules of chess: every position is counted right', () => {
  for (const [fen, depth, positions] of [
    [undefined, 4, 197281],
    ['r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1', 3, 97862],
    ['8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1', 4, 43238],
    ['r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1', 3, 9467],
    ['rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8', 3, 62379],
  ]) {
    const game = new Chess(fen), before = game.fen(), key = game.key;
    assert.equal(count(game, depth), positions, before);
    assert.equal(game.fen(), before, 'taking moves back restores everything');
    assert.equal(game.key, key);
  }
});

test('games end as they should', () => {
  const fool = go(new Chess(), 'f2f3', 'e7e5', 'g2g4', 'd8h4');
  assert.deepEqual(fool.ending(), { how: 'checkmate', winner: BLACK });
  assert.equal(new Chess('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1').ending().how, 'stalemate');
  assert.equal(new Chess('7k/8/6K1/8/8/8/8/5B2 w - - 0 1').ending().how, 'too few pieces to win');
  assert.equal(new Chess('7k/8/6K1/8/8/8/P7/8 w - - 100 80').ending().how, 'fifty moves without progress');
  const twice = go(new Chess(), 'g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1');
  assert.equal(twice.ending(), null);
  go(twice, 'f6g8');
  assert.equal(twice.ending().how, 'the same position three times');
  assert.equal(new Chess().ending(), null);
  assert.equal(new Chess().turn, WHITE);
});

test('keys follow the position, whatever way led to it', () => {
  const a = go(new Chess(), 'g1f3', 'g8f6', 'b1c3', 'b8c6'), b = go(new Chess(), 'b1c3', 'b8c6', 'g1f3', 'g8f6');
  assert.equal(a.key, b.key);
  assert.equal(a.key, a.makeKey());
  assert.notEqual(a.key, new Chess().key);
  const pass = go(new Chess(), 'e2e4', 'a7a6', 'e4e5', 'd7d5');
  assert.equal(pass.passing, squareOf('d6'));
  assert.equal(pass.key, pass.makeKey());
});

const { ChessLearner, MATE, STAGES, empty, gain, think, trained, worth } = require('../core/chess-learner');
const { seededRandom } = require('../core/nn');

test('it finds a mate, and does not hang its queen', () => {
  const book = empty();
  [0, 1, 3, 3, 5, 9].forEach((v, k) => book.fill(v, k << 7, (k << 7) + 128));
  const mate = think(new Chess('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1'), book, seededRandom(1));
  assert.equal(nameOf(read(mate.move).to), 'd8');
  assert.ok(mate.value > MATE - 5);
  // the pawn on d5 is protected, so the queen leaves it alone
  const safe = think(new Chess('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1'), book, seededRandom(1));
  assert.notEqual(nameOf(read(safe.move).to), 'd5');
  // a pawn about to be promoted is promoted to a queen
  assert.equal(read(think(new Chess('8/P6k/8/8/8/8/8/K7 w - - 0 1'), book, seededRandom(1)).move).into, QUEEN);
});

test('the change that a move makes to the count is right for every kind of move', () => {
  const random = seededRandom(3), w = empty().map(() => random());
  for (const fen of ['r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1', 'r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 b kq - 0 1', 'rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3']) {
    const game = new Chess(fen), sign = game.turn ? -1 : 1, before = sign * worth(game, w);
    for (const m of game.moves()) { const d = gain(game, m, w); game.play(m); assert.ok(Math.abs(sign * worth(game, w) - before - d) < 1e-9); game.back(); }
  }
});

test('from nothing but results it learns to beat random play, and that the queen is worth most', () => {
  let good = 0, order = 0;
  for (const seed of [1, 2, 3]) {
    const learner = new ChessLearner({ model: 'pieces', curiosity: 0.3, rate: 0.003 }, seed);
    assert.ok(learner.w.every((v) => v === 0));
    for (let i = 0; i < 150; i++) learner.step();
    const v = learner.pieces();
    if (learner.scores().exam >= 0.85) good++;
    if (v[4] === Math.max(...v)) order++;
    const replay = new Chess(); for (const m of learner.moves) assert.ok(replay.play(m));
    assert.equal(replay.fen(), learner.game.fen(), 'the last game can be looked through');
  }
  assert.ok(good >= 2 && order >= 2, `${good} and ${order} of 3`);
});

test('the players trained beforehand get better from stage to stage', () => {
  assert.deepEqual(STAGES, [1000, 5000, 40000]);
  const play = (a, b, games, seed) => {
    const random = seededRandom(seed);
    let points = 0;
    for (let i = 0; i < games; i++) {
      const game = new Chess();
      let end = null;
      for (let k = 0; k < 160 && !(end = game.ending()); k++) {
        const w = (game.turn ? 1 : 0) === i % 2 ? a : b, all = game.moves();
        game.play(w && k > 5 ? think(game, w, random).move : all[Math.floor(random() * all.length)]);
      }
      points += !end || end.winner === null ? 0.5 : (end.winner ? 1 : 0) === i % 2 ? 1 : 0;
    }
    return points / games;
  };
  assert.ok(play(trained(1000), null, 12, 1) > 0.85, 'even the first beats random play');
  assert.ok(play(trained(40000), trained(1000), 20, 2) > 0.7);
  assert.ok(play(trained(40000), trained(5000), 20, 3) > 0.6);
});
