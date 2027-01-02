// A chess player that learns from the results of its own games, and from nothing else.
//
// What it knows is a worth for each kind of piece ("pieces", 5 numbers), or for each kind on each
// square ("places", 384 numbers). The worth of a position is the sum over its own pieces minus the
// sum over the enemy's. Squeezed to between 0 and 1, it is the chance to win. At first every
// number is zero, so it plays at random. After each game it looks at positions from the last
// games again, and turns the numbers so that they would have told the result better.
//
// To choose a move it tries each one, lets the captures that follow play out, and takes the best.
const { Chess, KING, PAWN, WHITE } = require('./chess');
const { seededRandom } = require('./nn');

const MATE = 1000, MODELS = {
  pieces: { name: 'Five numbers', about: 'A worth for each kind of piece: pawn, knight, bishop, rook and queen. It learns within a hundred games or so.' },
  places: { name: 'A number for every square', about: '384 numbers: what each kind of piece is worth on each square. It can learn where pieces belong, but needs far more games.' },
};
const empty = () => new Float64Array(1024);
// Where the worth of a piece on a square is kept: seen from its own side of the board.
const slot = (p, sq) => ((p & 7) << 7) | (p & 8 ? sq ^ 112 : sq);

function worth(game, w) { // for white
  let sum = 0;
  const b = game.board;
  for (let sq = 0; sq < 120; sq++) {
    if (sq & 0x88) { sq += 7; continue; }
    const p = b[sq];
    if (p) sum += p & 8 ? -w[slot(p, sq)] : w[slot(p, sq)];
  }
  return sum;
}
// How much a move changes the worth, for the side that makes it.
function gain(game, move, w) {
  const b = game.board, from = move & 127, to = (move >> 7) & 127, into = (move >> 14) & 7, flag = move >> 17, p = b[from], me = p & 8;
  const at = flag === 2 ? to + (me ? -16 : 16) : to, taken = b[at];
  let d = w[slot(into ? into + me : p, to)] - w[slot(p, from)];
  if (taken) d += w[slot(taken, at)];
  if (flag === 1) { const rook = 4 + me; d += w[slot(rook, to > from ? to - 1 : to + 1)] - w[slot(rook, to > from ? to + 1 : to - 2)]; }
  return d;
}
const ordered = (game, moves, w) => { const list = moves.map((m) => [m, gain(game, m, w)]); return list.sort((a, b) => b[1] - a[1]); };

// Lets the captures play out. `sum` is the worth for the side to move, and either side may stop.
function calm(game, sum, w, low, high, depth, count) {
  count.n++;
  if (sum >= high || depth === 0) return sum;
  let best = sum;
  if (best > low) low = best;
  for (const [m, d] of ordered(game, game.pseudo(true), w)) {
    if (!game.play(m)) continue;
    const v = -calm(game, -(sum + d), w, -high, -low, depth - 1, count);
    game.back();
    if (v > best) { best = v; if (v > low) low = v; if (v >= high) break; }
  }
  return best;
}
function search(game, sum, w, low, high, depth, ply, count) {
  if (game.repeated() > 1 || game.quiet >= 100) return 0;
  const check = game.inCheck();
  if (depth === 0) {
    if (!check) return calm(game, sum, w, low, high, 4, count);
    if (game.moves().length === 0) return ply - MATE;
    return calm(game, sum, w, low, high, 4, count);
  }
  count.n++;
  let best = -Infinity;
  for (const [m, d] of ordered(game, game.pseudo(false), w)) {
    if (!game.play(m)) continue;
    const v = -search(game, -(sum + d), w, -high, -low, depth - 1, ply + 1, count);
    game.back();
    if (v > best) { best = v; if (v > low) low = v; if (v >= high) break; }
  }
  return best === -Infinity ? (check ? ply - MATE : 0) : best;
}
// The best move by its numbers. `ahead` is how many answers it looks at before the captures: 0 is
// what it does while training. Moves it finds equally good are drawn by lot.
function think(game, w, random, ahead = 0) {
  const sum = (game.turn ? -1 : 1) * worth(game, w), count = { n: 0 };
  let best = null, value = -Infinity;
  for (const [m, d] of ordered(game, game.moves(), w)) {
    game.play(m);
    const luck = random() * 1e-5, v = luck - search(game, -(sum + d), w, -Infinity, value === -Infinity ? Infinity : -(value - 1e-5), ahead, 1, count);
    game.back();
    if (v > value) { value = v; best = m; }
  }
  return { move: best, value, looked: count.n };
}

const LONGEST = 160, KEEP = 24000; // half moves in a practice game, positions remembered

class ChessLearner {
  constructor(settings, seed = 1, start = null) {
    this.settings = settings; this.random = seededRandom(seed); this.steps = 0;
    this.w = start ? Float64Array.from(start) : empty();
    this.base = new Float64Array(8); this.own = empty(); // worth of a kind, and what a square adds to it
    if (start) { this.pieces().forEach((v, i) => { this.base[i + 1] = v; }); for (let j = 128; j < 1024; j++) this.own[j] = this.w[j] - this.base[j >> 7]; }
    this.memory = []; this.at = 0;
    this.moves = [];   // of the last game
    this.results = []; // 'white', 'black' or 'draw' for each practice game
    this.exams = [];   // against a player that moves at random: 1, 0.5 or 0
    this.game = new Chess(); this.last = null; this.how = null;
  }

  // One game against itself. Every fifth is an exam against random moves instead, and is not learned from.
  step() {
    const exam = this.steps % 5 === 4, side = (this.steps / 5 | 0) % 2 ? 8 : WHITE;
    const game = new Chess(), seen = [], played = [], keep = this.settings.keep || KEEP;
    let end = null, last = null;
    for (let k = 0; k < LONGEST; k++) {
      end = game.ending();
      if (end) break;
      // the first moves are drawn by lot, so that no two games are alike
      const lot = exam ? game.turn !== side : k < 4 || this.random() < this.settings.curiosity;
      if (lot) { const all = game.moves(); last = all[Math.floor(this.random() * all.length)]; } else last = think(game, this.w, this.random).move;
      game.play(last); played.push(last);
      if (!exam && k >= 4 && k % 6 === 4) seen.push(this.features(game));
    }
    this.game = game; this.moves = played; this.last = last; this.exam = exam ? side : null; this.how = end;
    const result = !end || end.winner === null ? 0.5 : end.winner === WHITE ? 1 : 0;
    if (exam) { this.exams.push(result === 0.5 ? 0.5 : (result === 1) === (side === WHITE) ? 1 : 0); if (this.exams.length > 200) this.exams.shift(); } else {
      this.results.push(result); if (this.results.length > 400) this.results.shift();
      for (const f of seen) { const entry = Object.freeze({ f, result }); if (this.memory.length < keep) this.memory.push(entry); else this.memory[this.at++ % keep] = entry; }
      this.study();
    }
    this.steps++;
  }

  // The pieces of a position as places in the list of numbers: white's as they are, black's as minus one minus that.
  features(game) {
    const out = [], places = this.settings.model === 'places';
    for (let sq = 0; sq < 120; sq++) {
      if (sq & 0x88) { sq += 7; continue; }
      const p = game.board[sq];
      if (!p || (!places && (p & 7) === KING)) continue;
      const i = places ? slot(p, sq) : (p & 7) << 7;
      out.push(p & 8 ? -1 - i : i);
    }
    return out;
  }

  // Compares what the numbers say about remembered positions with how those games ended. The
  // worth of a kind of piece is learned from every square it stands on. With a number for every
  // square, each square also learns by how much it differs from that.
  study() {
    const { base, own, memory, settings } = this, places = settings.model === 'places', rate = settings.rate, n = memory.length;
    if (!n) return;
    for (let i = 0; i < (settings.study || 400); i++) {
      const { f, result } = memory[Math.floor(this.random() * n)];
      let sum = 0;
      for (const x of f) { const j = x < 0 ? -1 - x : x, v = base[j >> 7] + own[j]; sum += x < 0 ? -v : v; }
      const push = rate * (result - 1 / (1 + Math.exp(-sum)));
      for (const x of f) {
        const j = x < 0 ? -1 - x : x, d = x < 0 ? -push : push;
        if (j >> 7 !== KING) base[j >> 7] += d;
        if (places) own[j] = own[j] * (1 - rate * 0.05) + d;
      }
    }
    for (let j = 128; j < 1024; j++) this.w[j] = base[j >> 7] + own[j];
  }

  // The worth of each kind of piece, on average over the squares it can stand on.
  pieces() {
    return [1, 2, 3, 4, 5].map((k) => {
      let sum = 0, n = 0;
      for (let sq = 0; sq < 120; sq++) if (!(sq & 0x88) && (k !== PAWN || (sq > 15 && sq < 112))) { sum += this.w[(k << 7) | sq]; n++; }
      return sum / n;
    });
  }

  scores() {
    const recent = this.exams.slice(-20), games = this.results.slice(-40), v = this.pieces(), pairs = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 3], [2, 3], [1, 4], [2, 4], [3, 4]];
    return {
      exam: recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : 0.5,
      order: pairs.filter(([a, b]) => v[a] < v[b]).length / pairs.length,
      decided: games.length ? games.filter((r) => r !== 0.5).length / games.length : 0,
    };
  }
}

// The numbers of the players that were trained beforehand, by scripts/train_chess.js.
const TRAINED = require('./chess-trained.json'), STAGES = Object.keys(TRAINED).map(Number);
function trained(games) {
  const w = empty(), list = TRAINED[games];
  let i = 0;
  for (let k = 1; k <= 6; k++) for (let sq = 0; sq < 120; sq++) if (!(sq & 0x88)) w[(k << 7) | sq] = list[i++] / 1000;
  return w;
}

module.exports = { STAGES, trained, ChessLearner, MODELS, MATE, empty, gain, slot, think, worth };
