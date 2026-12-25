// The river crossing: a farmer must take a wolf, a goat and a cabbage across a river.
// The boat carries the farmer and at most one other. Left without the farmer, the wolf
// eats the goat and the goat eats the cabbage.
//
// A position is [farmer, wolf, goat, cabbage], each 0 (near bank) or 1 (far bank).
// This puzzle has one size only, so `size` is ignored.

const safe = (p) => !((p[1] === p[2] && p[0] !== p[2]) || (p[2] === p[3] && p[0] !== p[2]));

const river = {
  symbols: 2,
  moves: ['alone', 'wolf', 'goat', 'cabbage'], // who is in the boat with the farmer
  start: () => [0, 0, 0, 0],
  scramble(size, random) {
    let p;
    do p = Array.from({ length: 4 }, () => Math.floor(random() * 2)); while (!safe(p));
    return p;
  },
  isSolved: (position) => position.every((bank) => bank === 1),
  // The new position, or null if the rules forbid the move.
  play(position, move) {
    if (move > 0 && position[move] !== position[0]) return null; // not on the farmer's bank
    const next = position.slice();
    next[0] = 1 - next[0];
    if (move > 0) next[move] = next[0];
    return safe(next) ? next : null; // nobody may be eaten
  },
};

// The true minimum number of crossings from every position, found by searching outwards
// from the solved position (every crossing can be undone). ONLY for marking.
const distance = new Map([['1111', 0]]);
for (const queue = [[1, 1, 1, 1]]; queue.length;) {
  const p = queue.shift();
  river.moves.forEach((_, m) => {
    const q = river.play(p, m);
    if (q && !distance.has(q.join(''))) { distance.set(q.join(''), distance.get(p.join('')) + 1); queue.push(q); }
  });
}
const fewestCrossings = (position) => distance.get(position.join(''));

module.exports = { river, fewestCrossings, safe };
