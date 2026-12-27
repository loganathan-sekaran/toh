// Tower of Hanoi and the river crossing. One scene for each sentence.
const { arrow, bar, bars, chip, chips, dot, line, loop, model, models, panel, pico, text } = require('./kit');

const three = (a, b, c, more) => [a, b, c].map((n, i) => model(`tower${n}`, 20 + 30 * i, 30, 26, { id: `peg${i}`, ...more }));
const guesses = (values, cues = []) => bars(values.map((v, i) => ['ABC'[i], v, cues[i], ['teal', 'orange', 'purple'][i]]), 54, 22, 17, 30, 11);
const FOUR = [[], [], [], []];
const chain = (list, y, more) => list.flatMap(([on, tone], i) => [dot(14 + 24 * i, y, tone || 'teal', { id: `unit${i}`, size: 11, on, ...more }), ...(i ? [arrow(2 + 24 * i, y, 10, { id: `to${i}`, tone: 'grey', on, how: 'fade' })] : [])]);

module.exports = {
  // Reinforcement learning
  'Nobody shows the learner the answer.': [...three(3, 0, 0), chip('the answer', 44, 52, { tone: 'grey' }), model('cross', 69, 51, 13, { on: 'nobody' })],
  'It tries moves, and the only feedback is a cost.': [loop('solving', 34, 28, 54), model('coin', 78, 18, 20, { on: 'feedback', how: 'down' }), chip('costs 1', 78, 42, { tone: 'red', on: 'cost' })],
  'From that alone, it has to work out what is good.': [loop('solving', 26, 30, 44), model('coin', 54, 28, 14), pico('think', 80, 30, 38, { on: 'work', how: 'right' }), model('bulb', 62, 10, 14, { on: 'good' })],
  // The cost of a move
  'Every move costs one, until the puzzle is solved.': [...models([['coin', 'move'], ['coin', 'costs'], ['coin', 'one'], ['coin', 'until']], 14, 14, 15, 13), loop('solving', 40, 40, 40), model('check', 82, 30, 24, { on: 'solved' })],
  'So the cheapest way to play is the shortest way.': [...models([['coin'], ['coin'], ['coin']], 18, 16, 12, 11), ...Array.from({ length: 7 }, (_, i) => model('coin', 12 + 10 * i, 42, 11, { id: `long${i}` })), model('check', 62, 16, 16, { on: 'cheapest' }), chip('shortest', 82, 16, { tone: 'green', on: 'shortest' }), model('cross', 88, 42, 14, { on: 'shortest' })],
  'Each extra disc doubles that shortest way and adds one: one disc takes one move, two take three, three take seven.': [...[1, 2, 3].flatMap((n, i) => [model(`tower${n}`, 20 + 30 * i, 24, 25, { id: `peg${i}`, on: ['disc', 'doubles', 'adds'][i] }), chip(['1 move', '3 moves', '7 moves'][i], 20 + 30 * i, 49, { tone: ['teal', 'blue', 'purple'][i], on: ['move', 'three', 'seven'][i], how: 'up' })])],
  // The notebook (Q-learning)
  'For each position, it keeps a guess of how many moves each choice will take to finish.': [model('notebook', 22, 28, 38, { on: 0 }), ...guesses([0.5, 0.5, 0.5], ['guess', 'moves', 'choice'])],
  'After every try, it rewrites one guess: one for this move, plus the best guess from where it landed.': [model('notebook', 22, 28, 38), ...guesses([0.5, 0.5, 0.5]).map((a) => (a.id === 'bar1' ? { ...a, go: [['rewrites', { v: 0.3 }]] } : a)), chip('1', 50, 54, { tone: 'red', on: 'one#2' }), text('+', 58, 54, { on: 'plus' }), chip('best guess', 77, 54, { tone: 'green', on: 'best' })],
  // Exploring
  'If it only repeated what already works, it might never find something better.': [model('house', 14, 32, 22), arrow(40, 40, 24, { tone: 'grey', on: 0 }), model('round_again', 40, 24, 20, { on: 'repeated', go: [['works', { r: 180 }]] }), model('gold_star', 82, 18, 24, { on: 'better', how: 'fade' }), chip('never found', 78, 44, { tone: 'grey', on: 'better' })],
  'So now and then it makes a random move, just to see what happens.': [model('house', 12, 34, 22), loop('dice', 41, 30, 28, { on: 'random' }), arrow(64, 24, 20, { turn: -20, tone: 'orange', on: 'move' }), model('gold_star', 86, 18, 22, { on: 'happens' })],
  // A neural network and its weights
  'A network is a chain of simple steps.': chain([['network'], ['chain'], ['simple'], ['steps']], 28),
  'Each step is controlled by numbers called weights.': [...chain(FOUR, 20), ...[0, 1, 2, 3].map((i) => model('knob', 14 + 24 * i, 40, 15, { id: `w${i}`, on: ['step', 'controlled', 'numbers', 'weights'][i], how: 'up' }))],
  'Learning means adjusting those numbers until the answers come out right.': [...chain(FOUR, 20), ...[0, 1, 2, 3].map((i) => model('knob', 14 + 24 * i, 40, 15, { id: `w${i}`, go: [['adjusting', { r: [40, -60, 90, 20][i] }], ['until', { r: [70, -30, 60, 50][i] }]] })), model('check', 92, 12, 15, { on: 'right' })],
  // Reading one disc at a time
  'This network reads the discs one by one, biggest first, carrying a small note from each disc to the next.': [model('tower3', 12, 30, 22), ...[['biggest', 18], ['first', 13], ['next', 9]].flatMap(([on, size], i) => [model('disc', 40 + 23 * i, 14, size, { id: `d${i}`, on, how: 'down' }), dot(40 + 23 * i, 38, 'teal', { id: `unit${i}`, size: 13, on })]), arrow(51.5, 38, 9, { tone: 'orange', on: 'note', calm: true }), arrow(74.5, 38, 9, { id: 'n2', tone: 'orange', on: 'next', calm: true }), model('envelope', 40, 38, 9, { on: 'carrying', go: [['note', { x: 63, hop: 9 }], ['next', { x: 86, hop: 9 }]] }), text('note', 40, 53, { size: 4.2, on: 'carrying', go: [['note', { x: 63 }], ['next', { x: 86 }]] })],
  'Because it uses the same weights for every disc, it works for a tower of any size.': [model('tower1', 17, 28, 22, { on: 'works' }), model('tower3', 47, 28, 24, { on: 'tower' }), model('tower5', 79, 26, 28, { on: 'any' }), model('knob', 47, 52, 12, { on: 'weights' }), chip('the same', 68, 52, { tone: 'orange', on: 'same' })],
  'This is a recurrent network.': [loop('relay', 50, 24, 74), chip('recurrent network', 50, 52, { tone: 'purple', size: 5.6, on: 'recurrent', how: 'up' })],
  // Backpropagation
  'When the network picks the wrong move, the error is traced backwards through the chain, step by step, to find which weights were to blame.': [loop('backward', 46, 27, 66), model('cross', 90, 22, 15, { on: 'wrong' }), chip('error', 90, 38, { tone: 'red', on: 'error' }), arrow(46, 52, 60, { turn: 180, tone: 'red', on: 'backwards' }), model('glass', 46, 25, 18, { on: 'find', from: { x: 70 }, go: [['find', { x: 46 }], ['weights', { x: 27 }]] })],
  'Each of those is nudged a little.': [model('knob', 26, 28, 28, { go: [['nudged', { r: 18 }]] }), model('knob', 74, 28, 28, { id: 'k2', go: [['nudged', { r: -15 }]] }), chip('a little', 50, 53, { tone: 'orange', on: 'little', how: 'up' })],
  // A rule or a memory
  'A learner can memorise the positions it has seen, or find the rule behind them.': [model('shelf', 26, 26, 40, { on: 'memorise', how: 'left' }), chip('memory', 26, 54, { tone: 'blue', on: 'seen' }), model('bulb', 76, 26, 34, { on: 'rule', how: 'right' }), chip('rule', 76, 54, { tone: 'green', on: 'behind' })],
  'Memorising gets hard fast, because the number of positions triples with every disc.': [...bars([['1 disc', 0.04, 'because', 'red'], ['2', 0.11, 'number', 'red'], ['3', 0.33, 'triples', 'red'], ['4 discs', 1, 'every', 'red']], 38, 28, 17, 42, 11), model('shelf', 13, 28, 20)],
  'Only a bigger, unseen puzzle tells the two apart.': [model('tower5', 50, 26, 34, { on: 'bigger' }), chip('new', 50, 50, { tone: 'orange', on: 'unseen' }), model('shelf', 14, 28, 20), model('bulb', 86, 28, 20), model('cross', 14, 46, 13, { on: 'apart' }), model('check', 86, 46, 14, { on: 'apart' })],
  // Starting small
  'It begins with one disc and moves up only when it has mastered a size.': [model('tower1', 18, 38, 24, { on: 0 }), model('check', 18, 14, 13, { on: 'up' }), model('tower2', 48, 34, 26, { on: 'up' }), model('check', 48, 10, 13, { id: 'c2', on: 'mastered' }), model('tower3', 80, 30, 28, { on: 'mastered' })],
  'On a large puzzle, a beginner would almost never reach the end, and would have nothing to learn from.': [model('tower5', 16, 34, 28), arrow(46, 34, 30, { tone: 'grey', on: 'beginner', how: 'left' }), model('snail', 40, 22, 18, { on: 'beginner', go: [['reach', { x: 50 }]] }), model('flag', 84, 28, 30), model('cross', 66, 34, 14, { on: 'never' }), chip('nothing learned', 50, 53, { tone: 'red', on: 'nothing', how: 'up' })],
  // Hyperparameters
  'Some numbers are chosen by the designer, not learned: how big each correction is, how much to practise, how much memory the network has.': [model('writer', 16, 30, 32), ...[['step size', 'correction'], ['practice', 'practise'], ['memory', 'memory']].flatMap(([n, on], i) => [model('knob', 42 + 22 * i, 24, 18, { id: `h${i}`, on: ['numbers', 'chosen', 'designer'][i], go: [[on, { r: 50 - 50 * i, beat: 1 }]] }), text(n, 42 + 22 * i, 41, { size: 4, on })])],
  'They are called hyperparameters, and choosing them well is half the work.': [...[0, 1, 2].map((i) => model('knob', 28 + 22 * i, 18, 18, { id: `h${i}`, from: { r: 50 - 50 * i } })), chip('hyperparameters', 50, 37, { tone: 'purple', size: 5.5, on: 'hyperparameters' }), bar(50, 52, 60, 6, { tone: 'orange', on: 'half', from: { v: 0.5 } })],

  // ---- the river: Positions and moves
  'A puzzle is a set of positions and the moves between them.': [...[[18, 16], [50, 14], [82, 18], [32, 44], [68, 44]].map(([x, y], i) => dot(x, y, 'teal', { id: `p${i}`, size: 10, on: i ? 'positions' : 0 })), ...[[34, 15, 0], [66, 16, 4], [25, 30, 62], [50, 44, 0], [75, 31, 118]].map(([x, y, turn], i) => arrow(x, y, 14, { id: `m${i}`, turn, tone: 'orange', on: 'moves', how: 'fade' }))],
  'Here a position is who stands on which bank, and a move is who crosses with the farmer.': [bar(14, 48, 30, 18, { id: 'left', tone: 'green', from: { v: 1 } }), bar(86, 48, 30, 18, { id: 'right', tone: 'green', from: { v: 1 } }), line(50, 53, 44, { thick: 7, tone: 'blue' }), model('wolf', 8, 30, 18, { on: 'stands' }), model('cabbage', 22, 33, 13, { on: 'bank' }), model('boat', 39, 41, 24, { go: [['crosses', { x: 59 }]] }), model('goat', 35, 28, 16, { go: [['crosses', { x: 55, hop: 0 }]] }), model('writer', 47, 26, 19, { on: 'who', go: [['crosses', { x: 67, hop: 0 }]] })],
  // The same learner
  'Nothing in the learner was changed for this puzzle.': [loop('machine', 50, 28, 46), loop('solving', 14, 28, 26), loop('river', 86, 28, 28, { on: 'puzzle' }), chip('the same', 50, 54, { tone: 'green', on: 'changed', how: 'up' })],
  'It still tries, pays one per move, keeps its notebook, and trains a model from it.': [loop('river', 14, 26, 25), model('coin', 38, 26, 17, { on: 'pays' }), model('notebook', 60, 26, 24, { on: 'notebook' }), loop('machine', 86, 28, 25, { on: 'trains' }), arrow(50, 50, 78, { tone: 'orange', on: 'keeps', how: 'left' })],
  'Only the rules are new.': [loop('machine', 28, 30, 40), model('rules', 72, 28, 36, { on: 'rules', how: 'right' }), chip('new', 88, 12, { tone: 'orange', on: 'new' })],
  // When memory is enough
  'This puzzle has only ten safe positions, and it never grows.': [...Array.from({ length: 10 }, (_, i) => chip(`${i + 1}`, 18 + 16 * (i % 5), 18 + 18 * Math.floor(i / 5), { tone: 'teal', size: 6, on: i / 14 })), model('padlock', 50, 51, 14, { on: 'never' })],
  'A model that simply remembers the best move for each one learns it almost at once.': [model('shelf', 26, 28, 42), ...bars([['try 1', 0.6, 'remembers', 'green'], ['try 2', 0.95, 'each', 'green'], ['try 3', 1, 'once', 'green']], 60, 26, 15, 32, 10)],
  // Choosing the model
  'A model that finds rules is worth its extra effort only when the problem is too big to remember, or keeps growing.': [model('bulb', 18, 26, 30, { go: [['worth', { beat: 1 }], ['effort', { beat: 2 }]] }), model('shelf', 50, 26, 28, { on: 'only' }), model('cross', 50, 26, 18, { on: 'remember' }), ...[5, 9, 14].map((s, i) => dot([70, 79, 91][i], 38 - s / 2, 'orange', { id: `g${i}`, size: s, on: ['big', 'keeps', 'growing'][i] }))],
  'Match the model to the problem.': [model('puzzle', 30, 28, 34, { go: [['problem', { x: 39 }]] }), model('puzzle', 74, 28, 34, { id: 'other', on: 'model', how: 'right', go: [['problem', { x: 66 }]] }), model('check', 52, 52, 13, { on: 'problem' })],
};
