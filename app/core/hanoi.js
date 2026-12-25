// Tower of Hanoi. The learner only ever talks to a puzzle through this object,
// so a different puzzle needs another file like this one and nothing else.
//
// A position is a list of peg numbers, LARGEST disc first: [0, 0, 2] means the two
// largest discs are on peg 0 and the smallest is on peg 2.

const MOVES = [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]]; // same order as toh.py

const hanoi = {
  symbols: 3, // each disc is described by one of 3 peg numbers
  moves: MOVES,
  start: (size) => Array(size).fill(0),
  scramble: (size, random) => Array.from({ length: size }, () => Math.floor(random() * 3)),
  isSolved: (position) => position.every((peg) => peg === 2),
  // The new position, or null if the rules forbid the move.
  play(position, move) {
    const [from, to] = MOVES[move];
    const disc = position.lastIndexOf(from); // last in the list = smallest = on top
    if (disc < 0 || position.lastIndexOf(to) > disc) return null;
    const next = position.slice();
    next[disc] = to;
    return next;
  },
};

// The true minimum number of moves. ONLY for showing the viewer how good an
// attempt was. The learner never calls it.
function fewestMoves(position) {
  let target = 2, total = 0;
  position.forEach((peg, i) => {
    if (peg !== target) {
      total += 2 ** (position.length - 1 - i);
      target = 3 - peg - target;
    }
  });
  return total;
}

module.exports = { hanoi, fewestMoves };
