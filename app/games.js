// Everything the app needs to know about a puzzle: its rules, and the words for talking
// about it. The learner and the screen know nothing else about any puzzle, so a new
// puzzle is a rules file in core/, an entry here, a board in boards.js, a card on the home
// screen (Shell.js) and its ideas (concepts.js).
const { hanoi, fewestMoves } = require('./core/hanoi');
const { river, fewestCrossings } = require('./core/river');

const PEGS = ['A', 'B', 'C'];
const WHO = ['farmer', 'wolf', 'goat', 'cabbage'];
const BANKS = ['near', 'far'];
const discs = (n) => `${n} ${n === 1 ? 'disc' : 'discs'}`;
const title = (word) => word[0].toUpperCase() + word.slice(1);

const GAMES = {
  hanoi: {
    name: 'Tower of Hanoi',
    heading: 'Watch it learn Hanoi',
    about: 'Move the whole tower to peg C, one disc at a time, never a bigger disc on a smaller one. It grows from 1 disc to 8.',
    puzzle: hanoi,
    fewest: fewestMoves,
    sizes: [1, 2, 3, 4, 5, 6, 7, 8],
    // Sizes nobody practises, for marking how far the learning carries. null = no such size.
    bigger: 10, far: 50,
    testSizes: [3, 4, 5, 6, 7, 8],
    sizeLabel: discs, rowLabel: discs, testLabel: discs,
    // A mixed-up start that is at least half as hard as the hardest one.
    hardStart(size, random) {
      let p;
      do p = hanoi.scramble(size, random); while (fewestMoves(p) < 2 ** (size - 1));
      return p;
    },
    moveName: (m) => hanoi.moves[m].map((p) => PEGS[p]).join(' to '),
    moveWidth: 54,
    sizesText: (list) => `${list.join(', ')} discs`,
    testNote: 'Try a size bigger than it has reached, to see whether what it knows carries over.',
    symbolNames: PEGS,
    itemName: (i, size) => String(size - i),
    tableTitle: (s) => `Disc on ${PEGS[s]}`,
    reading: 'It reads the discs from biggest to smallest.',
    topRow: 'Top row: disc number and the peg it is on.',
    allDone: 'It solved every size from 1 to 8 discs.',
    moved({ position, move }) {
      const [from, to] = hanoi.moves[move];
      return `Moved disc ${position.length - position.lastIndexOf(from)} from ${PEGS[from]} to ${PEGS[to]}.`;
    },
    refused({ position, move }) {
      const [from, to] = hanoi.moves[move];
      if (!position.includes(from)) return `Tried ${PEGS[from]} to ${PEGS[to]}, but ${PEGS[from]} is empty.`;
      return `Tried ${PEGS[from]} to ${PEGS[to]}, but a bigger disc can't go on a smaller one.`;
    },
  },

  river: {
    name: 'River crossing',
    heading: 'Watch it learn the river crossing',
    about: 'A farmer must take a wolf, a goat and a cabbage across. The boat holds the farmer and one other. Left alone, the wolf eats the goat and the goat eats the cabbage. It has one fixed size.',
    puzzle: river,
    fewest: fewestCrossings,
    sizes: [4],
    bigger: null, far: null,
    testSizes: [4],
    sizeLabel: () => 'the crossing', rowLabel: () => 'Crossing', testLabel: () => 'Mixed-up start',
    hardStart(size, random) {
      let p;
      do p = river.scramble(size, random); while (river.isSolved(p) || p.every((bank) => bank === 0));
      return p;
    },
    moveName: (m) => (m ? `With ${WHO[m]}` : 'Alone'),
    moveWidth: 96,
    sizesText: () => 'the crossing',
    testNote: 'This puzzle has only 9 unsolved positions and practice visits them all, so here the test cannot tell a rule from a memory.',
    symbolNames: BANKS,
    itemName: (i) => title(WHO[i]),
    tableTitle: (s) => `On the ${BANKS[s]} bank`,
    reading: 'It reads who is on which bank, one at a time: farmer, wolf, goat, cabbage.',
    topRow: 'Top row: who, and the bank they are on.',
    allDone: 'It gets everyone across in the fewest crossings.',
    moved: ({ move }) => (move ? `The farmer took the ${WHO[move]} across.` : 'The farmer crossed alone.'),
    refused({ position, move }) {
      if (move && position[move] !== position[0]) return `Tried to take the ${WHO[move]}, but it is on the other bank.`;
      const next = position.slice();
      next[0] = 1 - next[0];
      if (move) next[move] = next[0];
      const pairs = [];
      if (next[1] === next[2] && next[0] !== next[2]) pairs.push('the wolf with the goat');
      if (next[2] === next[3] && next[0] !== next[2]) pairs.push('the goat with the cabbage');
      const eaten = pairs.join(', and ');
      return `Tried to cross ${move ? `with the ${WHO[move]}` : 'alone'}, but that would leave ${eaten}.`;
    },
  },
};

module.exports = { GAMES };
