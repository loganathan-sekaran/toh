// The rules of chess, complete: castling, en passant, promotion, and all the ways to draw.
//
// The board is 16 wide and 8 high in one array, of which the left half is used ("0x88"): a square
// is off the board exactly when `square & 0x88` is not nought. a8 is 0, h1 is 119.
// A piece is its kind plus its colour: 1 pawn, 2 knight, 3 bishop, 4 rook, 5 queen, 6 king, and
// 8 more for black.
const PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6, WHITE = 0, BLACK = 8;
const LETTERS = '.pnbrqk', START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const JUMPS = [-33, -31, -18, -14, 14, 18, 31, 33], ROUND = [-17, -16, -15, -1, 1, 15, 16, 17], SLANTS = [-17, -15, 15, 17], STRAIGHTS = [-16, -1, 1, 16];
const RAYS = { [BISHOP]: SLANTS, [ROOK]: STRAIGHTS, [QUEEN]: ROUND };
// Castling rights are bits: 1 and 2 for white (king's side, queen's side), 4 and 8 for black.
const KEEPS = new Uint8Array(128).fill(15);
KEEPS[0] = 7; KEEPS[7] = 11; KEEPS[4] = 3; KEEPS[112] = 13; KEEPS[119] = 14; KEEPS[116] = 12;

const nameOf = (sq) => 'abcdefgh'[sq & 7] + (8 - (sq >> 4));
const squareOf = (name) => 'abcdefgh'.indexOf(name[0]) + 16 * (8 - Number(name[1]));

// Two random numbers for each piece on each square. Their sums tell positions apart, for the rule
// of three repetitions. They are fixed, so a position always has the same key.
let seed = 20261226;
const random31 = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; let x = seed; x ^= x >>> 15; x = Math.imul(x, 2246822519) >>> 0; return (x ^ (x >>> 13)) & 0x3fffffff; };
const KEYS = Array.from({ length: 16 }, () => Int32Array.from({ length: 128 }, random31)), RIGHTS = Int32Array.from({ length: 16 }, random31), PASSING = Int32Array.from({ length: 128 }, random31), TURN = random31();

class Chess {
  constructor(fen = START) {
    const [rows, turn, rights, passing, half, full] = fen.split(' ');
    this.board = new Uint8Array(128);
    this.kings = [0, 0];
    let sq = 0;
    for (const ch of rows) {
      if (ch === '/') sq += 8;
      else if (ch >= '1' && ch <= '8') sq += Number(ch);
      else {
        const kind = LETTERS.indexOf(ch.toLowerCase()), black = ch === ch.toLowerCase();
        this.board[sq] = kind + (black ? BLACK : WHITE);
        if (kind === KING) this.kings[black ? 1 : 0] = sq;
        sq++;
      }
    }
    this.turn = turn === 'b' ? BLACK : WHITE;
    this.rights = (rights.includes('K') ? 1 : 0) + (rights.includes('Q') ? 2 : 0) + (rights.includes('k') ? 4 : 0) + (rights.includes('q') ? 8 : 0);
    this.passing = !passing || passing === '-' ? -1 : squareOf(passing); // the square behind a pawn that just went two
    this.quiet = Number(half) || 0; // half moves since a capture or a pawn move
    this.number = Number(full) || 1;
    this.key = this.makeKey();
    this.past = []; // what is needed to take a move back
  }

  fen() {
    const rows = [];
    for (let y = 0; y < 8; y++) {
      let row = '', gap = 0;
      for (let x = 0; x < 8; x++) {
        const p = this.board[16 * y + x];
        if (!p) { gap++; continue; }
        if (gap) { row += gap; gap = 0; }
        const letter = LETTERS[p & 7];
        row += p & BLACK ? letter : letter.toUpperCase();
      }
      rows.push(row + (gap || ''));
    }
    const rights = ['K', 'Q', 'k', 'q'].filter((_, i) => this.rights & (1 << i)).join('') || '-';
    return `${rows.join('/')} ${this.turn ? 'b' : 'w'} ${rights} ${this.passing < 0 ? '-' : nameOf(this.passing)} ${this.quiet} ${this.number}`;
  }

  makeKey() {
    let key = RIGHTS[this.rights] ^ (this.turn ? TURN : 0) ^ (this.passing < 0 ? 0 : PASSING[this.passing]);
    for (let sq = 0; sq < 120; sq++) if (!(sq & 0x88) && this.board[sq]) key ^= KEYS[this.board[sq]][sq];
    return key;
  }

  // Whether `side` attacks a square.
  attacked(sq, side) {
    const b = this.board, down = side === WHITE ? 1 : -1; // white pawns stand below what they attack
    for (const d of [15, 17]) { const from = sq + down * d; if (!(from & 0x88) && b[from] === PAWN + side) return true; }
    for (let i = 0; i < 8; i++) { const from = sq + JUMPS[i]; if (!(from & 0x88) && b[from] === KNIGHT + side) return true; }
    for (let i = 0; i < 8; i++) {
      const d = ROUND[i], straight = d === 1 || d === -1 || d === 16 || d === -16;
      let from = sq + d, first = true;
      while (!(from & 0x88)) {
        const p = b[from];
        if (p) {
          if ((p & 8) === side) { const k = p & 7; if (k === QUEEN || k === (straight ? ROOK : BISHOP) || (first && k === KING)) return true; }
          break;
        }
        from += d; first = false;
      }
    }
    return false;
  }
  inCheck(side = this.turn) { return this.attacked(this.kings[side ? 1 : 0], side ^ 8); }

  // A move is one number: from, to, what a pawn turns into, and whether it is castling (1),
  // en passant (2) or a pawn going two squares (3).
  pseudo(capturesOnly) {
    const b = this.board, me = this.turn, out = [];
    for (let from = 0; from < 120; from++) {
      if (from & 0x88) { from += 7; continue; }
      const p = b[from];
      if (!p || (p & 8) !== me) continue;
      const kind = p & 7;
      if (kind === PAWN) {
        const step = me ? 16 : -16, last = me ? 7 : 0, home = me ? 1 : 6;
        const put = (to, flag) => { if (to >> 4 === last) for (let k = QUEEN; k >= KNIGHT; k--) out.push(from | (to << 7) | (k << 14)); else out.push(from | (to << 7) | (flag << 17)); };
        const one = from + step;
        if (!b[one]) {
          if (!capturesOnly || one >> 4 === last) put(one, 0);
          if (!capturesOnly && from >> 4 === home && !b[one + step]) put(one + step, 3);
        }
        for (const to of [one - 1, one + 1]) {
          if (to & 0x88) continue;
          if (b[to] ? (b[to] & 8) !== me : false) put(to, 0);
          else if (to === this.passing) put(to, 2);
        }
      } else if (kind === KNIGHT || kind === KING) {
        const list = kind === KNIGHT ? JUMPS : ROUND;
        for (let i = 0; i < 8; i++) {
          const to = from + list[i];
          if (to & 0x88) continue;
          if (b[to] ? (b[to] & 8) !== me : !capturesOnly) out.push(from | (to << 7));
        }
        if (kind === KING && !capturesOnly) {
          const row = me ? 0 : 112, mine = me ? this.rights >> 2 : this.rights & 3, foe = me ^ 8;
          if (mine && from === row + 4 && !this.attacked(from, foe)) {
            if ((mine & 1) && !b[row + 5] && !b[row + 6] && !this.attacked(row + 5, foe)) out.push(from | ((row + 6) << 7) | (1 << 17));
            if ((mine & 2) && !b[row + 3] && !b[row + 2] && !b[row + 1] && !this.attacked(row + 3, foe)) out.push(from | ((row + 2) << 7) | (1 << 17));
          }
        }
      } else {
        for (const d of RAYS[kind]) {
          for (let to = from + d; !(to & 0x88); to += d) {
            if (b[to]) { if ((b[to] & 8) !== me) out.push(from | (to << 7)); break; }
            if (!capturesOnly) out.push(from | (to << 7));
          }
        }
      }
    }
    return out;
  }

  // Plays a move. Returns false, and leaves the board as it was, if it would leave the own king
  // in check.
  play(move) {
    const b = this.board, from = move & 127, to = (move >> 7) & 127, into = (move >> 14) & 7, flag = move >> 17;
    const me = this.turn, p = b[from], at = flag === 2 ? to + (me ? -16 : 16) : to, taken = b[at];
    this.past.push([move, taken, this.rights, this.passing, this.quiet, this.key]);
    let key = this.key ^ RIGHTS[this.rights] ^ (this.passing < 0 ? 0 : PASSING[this.passing]) ^ KEYS[p][from];
    if (taken) { b[at] = 0; key ^= KEYS[taken][at]; }
    b[from] = 0;
    const now = into ? into + me : p;
    b[to] = now; key ^= KEYS[now][to];
    if ((p & 7) === KING) this.kings[me ? 1 : 0] = to;
    if (flag === 1) {
      const a = to > from ? to + 1 : to - 2, z = to > from ? to - 1 : to + 1, rook = ROOK + me;
      b[a] = 0; b[z] = rook; key ^= KEYS[rook][a] ^ KEYS[rook][z];
    }
    this.rights &= KEEPS[from] & KEEPS[to];
    this.passing = flag === 3 && this.canPass(to, me) ? (from + to) >> 1 : -1;
    this.quiet = taken || (p & 7) === PAWN ? 0 : this.quiet + 1;
    if (me) this.number++;
    this.turn = me ^ 8;
    this.key = key ^ RIGHTS[this.rights] ^ (this.passing < 0 ? 0 : PASSING[this.passing]) ^ TURN;
    if (this.attacked(this.kings[me ? 1 : 0], this.turn)) { this.back(); return false; }
    return true;
  }
  // En passant is only noted when an enemy pawn stands ready for it, so that otherwise equal positions have equal keys.
  canPass(to, me) {
    const foe = PAWN + (me ^ 8);
    return (!((to - 1) & 0x88) && this.board[to - 1] === foe) || (!((to + 1) & 0x88) && this.board[to + 1] === foe);
  }
  back() {
    const [move, taken, rights, passing, quiet, key] = this.past.pop();
    const b = this.board, from = move & 127, to = (move >> 7) & 127, into = (move >> 14) & 7, flag = move >> 17;
    const me = this.turn ^ 8;
    this.turn = me;
    if (me) this.number--;
    b[from] = into ? PAWN + me : b[to];
    b[to] = 0;
    if (taken) b[flag === 2 ? to + (me ? -16 : 16) : to] = taken;
    if ((b[from] & 7) === KING) this.kings[me ? 1 : 0] = from;
    if (flag === 1) { const a = to > from ? to + 1 : to - 2, z = to > from ? to - 1 : to + 1; b[a] = b[z]; b[z] = 0; }
    this.rights = rights; this.passing = passing; this.quiet = quiet; this.key = key;
  }

  moves() { return this.pseudo(false).filter((m) => { if (!this.play(m)) return false; this.back(); return true; }); }

  repeated() {
    let n = 1;
    for (let i = this.past.length - 2; i >= 0 && i >= this.past.length - this.quiet; i -= 2) if (this.past[i][5] === this.key) n++;
    return n;
  }
  // Neither side has enough pieces left to win: bare kings, or one knight or bishop.
  bare() {
    let small = 0;
    for (let sq = 0; sq < 120; sq++) {
      if (sq & 0x88) continue;
      const k = this.board[sq] & 7;
      if (k === PAWN || k === ROOK || k === QUEEN) return false;
      if (k === KNIGHT || k === BISHOP) small++;
    }
    return small < 2;
  }
  // null while the game goes on. `winner` is WHITE, BLACK or null for a draw.
  ending(moves = this.moves()) {
    if (moves.length === 0) return this.inCheck() ? { how: 'checkmate', winner: this.turn ^ 8 } : { how: 'stalemate', winner: null };
    if (this.quiet >= 100) return { how: 'fifty moves without progress', winner: null };
    if (this.repeated() >= 3) return { how: 'the same position three times', winner: null };
    if (this.bare()) return { how: 'too few pieces to win', winner: null };
    return null;
  }
}
const read = (move) => ({ from: move & 127, to: (move >> 7) & 127, into: (move >> 14) & 7, castle: move >> 17 === 1, passing: move >> 17 === 2 });

module.exports = { Chess, START, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, WHITE, BLACK, nameOf, squareOf, read };
