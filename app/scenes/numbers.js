// Digits, a line, the boundary, flowers and clusters. One scene for each sentence.
const { arrow, bar, bars, chip, chips, cloud, dot, grid, line, loop, model, models, panel, pico, text } = require('./kit');

const SEVEN = ['00000000', '01111110', '00000110', '00001100', '00011000', '00110000', '00110000', '00000000'];
const SMALL = ['0110', '0011', '0010', '0100'];
const ten = (values, on, y = 28) => values.flatMap((v, i) => [bar(9 + 9.1 * i, y, 6, 34, { id: `d${i}`, up: true, tone: v === Math.max(...values) ? 'green' : 'teal', on, from: { v } }), text(`${i}`, 9 + 9.1 * i, y + 22, { id: `n${i}`, size: 4.4 })]);
const BELIEF = [0.05, 0.12, 0.05, 0.08, 0.05, 0.03, 0.03, 0.9, 0.05, 0.2];
const HOUSES = [[18, 44], [30, 36], [42, 34], [55, 24], [68, 21], [80, 11]];
const homes = (more) => cloud('orange', HOUSES, 'home', { size: 5, ...more });
const fit = (more) => line(50, 28, 88, { id: 'fit', tone: 'teal', thick: 1.4, from: { r: -27 }, ...more });
const BLUE = [[16, 14], [26, 22], [18, 32], [32, 12], [30, 36]], RUST = [[70, 28], [82, 20], [76, 44], [88, 38], [64, 46]];
const both = (more) => [...cloud('blue', BLUE, 'b', { size: 6, ...more }), ...cloud('orange', RUST, 'o', { size: 6, ...more })];
const border = (r, more) => line(50, 30, 80, { id: 'border', tone: 'navy', thick: 1.4, from: { r }, ...more });
const corners = (more) => [...cloud('blue', [[22, 12], [30, 18], [72, 42], [80, 48]], 'x', { size: 6, ...more }), ...cloud('orange', [[72, 12], [80, 18], [22, 42], [30, 48]], 'y', { size: 6, ...more })];
const GROUPS = [['teal', [[16, 14], [26, 11], [22, 24], [32, 20]]], ['orange', [[70, 12], [80, 18], [84, 9], [74, 24]]], ['purple', [[44, 44], [54, 40], [50, 51], [60, 48]]]];
const groups = (tone, more) => GROUPS.flatMap(([own, places], i) => cloud(tone || own, places, `g${i}-`, { size: 5, ...more }));
const CENTRES = [[24, 17], [77, 16], [52, 46]];

module.exports = {
  // ---- digits: Supervised learning
  'Every training picture comes with its correct answer.': [grid(SEVEN, 32, 28, 38, { on: 0 }), arrow(60, 28, 10, { tone: 'orange', on: 'comes', how: 'fade' }), chip('7', 78, 28, { tone: 'green', size: 14, on: 'answer' })],
  'The model answers, is told how wrong it was, and is corrected.': [loop('machine', 30, 32, 42), chip('1?', 66, 20, { tone: 'blue', size: 9, on: 'answers', go: [['corrected', { text: '7' }]] }), model('cross', 84, 18, 16, { on: 'wrong', off: 'corrected' }), model('check', 84, 18, 18, { on: 'corrected' }), model('wrench', 72, 44, 16, { on: 'corrected' })],
  'No trial and error is needed.': [model('gamepad', 34, 28, 30), model('cross', 34, 28, 24, { on: 'no' }), chip('answers are given', 74, 28, { tone: 'green', size: 4.4, on: 'needed' })],
  // A picture is numbers
  'To a network, a picture is a grid of numbers, one for each pixel, saying how much ink is there.': [grid(SEVEN, 26, 28, 42, { on: 'picture' }), grid(SEVEN, 74, 28, 42, { id: 'num', numbers: true, on: 'grid', how: 'right' }), panel(28.6, 15, 8, 8, { hollow: true, tone: 'orange', on: 'pixel' }), panel(76.6, 15, 8, 8, { id: 'same', hollow: true, tone: 'orange', on: 'ink' })],
  'Here that is eight by eight: sixty-four numbers.': [grid(SEVEN, 36, 30, 40, { id: 'num', numbers: true }), text('8', 36, 5, { tone: 'orange', on: 'eight' }), text('8', 11, 30, { id: 'side', tone: 'orange', on: 'eight#2' }), chip('64', 78, 30, { tone: 'orange', size: 13, on: 'sixty-four' })],
  // A filter (convolution)
  'A filter is a small pattern, three pixels by three.': [grid(['001', '010', '100'], 50, 28, 32, { on: 'filter' }), text('3', 50, 6, { tone: 'orange', on: 'three' }), text('3', 28, 28, { id: 'side', tone: 'orange', on: 'three#2' })],
  'It is slid over the whole picture, and wherever the picture matches the pattern, it responds.': [grid(SEVEN, 50, 30, 48), panel(35, 15, 18, 18, { id: 'f', hollow: true, tone: 'orange', go: [['over', { x: 47 }], ['whole', { x: 65 }], ['wherever', { x: 59, y: 27 }], ['matches', { x: 53, y: 33 }]] }), model('bulb', 88, 20, 22, { on: 'responds' })],
  'One filter finds its stroke anywhere.': [grid(SEVEN, 26, 28, 40), panel(28, 31, 15, 15, { id: 'f', hollow: true, tone: 'orange' }), grid(SEVEN, 74, 32, 40, { id: 'two', on: 'anywhere', how: 'right' }), panel(76, 35, 15, 15, { id: 'f2', hollow: true, tone: 'orange', on: 'anywhere' })],
  // Pooling
  'After a filter has looked everywhere, only the strongest response in each small block is kept.': [grid(['2914', '3126', '1752', '4380'], 30, 28, 40, { numbers: true }), panel(20, 18, 21, 21, { hollow: true, tone: 'orange', on: 'block' }), arrow(59, 28, 9, { tone: 'orange', on: 'strongest', how: 'fade' }), chip('9', 78, 28, { tone: 'orange', size: 13, on: 'kept' })],
  'The picture gets smaller, and small shifts matter less.': [grid(['2914', '3126', '1752', '4380'], 26, 28, 40, { numbers: true }), arrow(56, 28, 9, { tone: 'orange', on: 'gets' }), grid(['96', '78'], 78, 28, 22, { id: 'less', numbers: true, on: 'smaller' }), chip('still the same', 76, 50, { tone: 'green', on: 'less' })],
  // Ten answers at once
  'The network does not name one digit.': [loop('machine', 30, 30, 42), chip('7', 76, 28, { tone: 'grey', size: 12 }), model('cross', 76, 28, 24, { on: 'not' })],
  'It gives each of the ten digits a share of belief, and the shares add up to one whole.': [...ten(BELIEF.map((v) => v * 0.62), 'ten'), chip('all together: 1', 50, 57, { tone: 'orange', size: 4, on: 'whole', how: 'up' })],
  'The largest share is its answer.': [...ten(BELIEF.map((v) => v * 0.62)), panel(72.7, 32, 10, 48, { hollow: true, tone: 'orange', on: 'largest' }), model('check', 88, 12, 14, { on: 'answer' })],
  // The error, and each correction
  'The error is how far those ten beliefs are from the true label.': [...bars([['belief in 7', 0.55, 0], ['true label', 1, 'true', 'green']], 32, 26, 34, 36, 15), arrow(49, 14, 12, { tone: 'red', turn: 90, on: 'far', how: 'fade' }), chip('error', 86, 26, { tone: 'red', on: 'label' })],
  'Backpropagation traces the error back to every weight, and each weight moves a small step to reduce it.': [loop('networks', 40, 24, 42), chip('error', 86, 14, { tone: 'red' }), arrow(66, 14, 16, { turn: 180, tone: 'red', on: 'traces', how: 'right' }), ...[0, 1, 2].map((i) => model('knob', 24 + 24 * i, 50, 14, { id: `k${i}`, on: 'weight', go: [['moves', { r: [20, -25, 15][i] }]] }))],
  'The size of that step is the learning rate.': [...[0, 1, 2].map((i) => model('knob', 24 + 24 * i, 18, 18, { id: `k${i}`, from: { r: [20, -25, 15][i] } })), model('ruler', 48, 38, 40, { on: 'size' }), chip('learning rate', 48, 53, { tone: 'purple', on: 'learning', how: 'up' })],
  // Batches
  'It does not correct itself after every single picture.': [grid(SEVEN, 26, 28, 30), arrow(50, 28, 10, { tone: 'orange' }), model('wrench', 74, 28, 26), model('cross', 74, 28, 22, { on: 'not' })],
  'It looks at a small batch, here sixteen, and makes one correction from their average.': [...Array.from({ length: 16 }, (_, i) => grid(SMALL, 12 + 12 * (i % 4), 10 + 13 * Math.floor(i / 4), 9, { id: `s${i}`, on: 0.15 + 0.02 * i })), arrow(62, 29, 10, { tone: 'orange', on: 'makes', how: 'fade' }), model('wrench', 82, 26, 24, { on: 'correction' }), chip('one', 82, 48, { tone: 'orange', on: 'average' })],
  'That is steadier.': [...[0, 1, 2, 3].map((i) => line(18 + 21.3 * i, 16, 26, { id: `z${i}`, turn: i % 2 ? -35 : 35, tone: 'grey' })), arrow(50, 42, 72, { tone: 'green', on: 'steadier', how: 'left' })],
  // Accuracy
  'Accuracy is the share of answers it gets right.': [model('check', 24, 28, 30), bar(66, 28, 52, 9, { tone: 'green', on: 'share', from: { v: 0.9 } }), text('accuracy', 66, 14, { on: 'accuracy' })],
  'Ninety right out of a hundred is ninety percent.': [bar(66, 28, 52, 9, { tone: 'green', from: { v: 0.9 } }), text('90 of 100', 20, 28, { size: 5.4, on: 'ninety' }), chip('90%', 66, 46, { tone: 'green', size: 8, on: 'percent' })],
  'The share it gets wrong is called the error rate.': [bar(62, 28, 52, 9, { tone: 'green', from: { v: 0.9 } }), panel(86, 28, 7, 13, { hollow: true, tone: 'red', on: 'wrong' }), chip('error rate 10%', 70, 47, { tone: 'red', on: 'error' }), model('cross', 18, 28, 24, { on: 'wrong' })],
  'Guessing among ten digits would score about ten percent.': [loop('nextword', 22, 28, 34), bar(68, 28, 48, 9, { tone: 'grey', on: 'score', from: { v: 0.1 } }), chip('10%', 68, 45, { tone: 'grey', size: 7, on: 'percent' })],
  // Overfitting
  'Given only a few pictures, a network can learn them by heart.': [...[0, 1, 2].map((i) => grid(SMALL, 14 + 16 * i, 28, 13, { id: `s${i}`, on: 'few' })), arrow(62, 28, 9, { tone: 'orange', on: 'learn', how: 'fade' }), model('shelf', 82, 28, 30, { on: 'heart' })],
  'It then scores perfectly on those, and poorly on new ones.': bars([['learned', 1, 'perfectly', 'green'], ['new', 0.3, 'poorly', 'red']], 36, 27, 28, 38, 15),
  'So always judge by pictures that were held back.': [model('safe', 34, 30, 34), grid(SMALL, 76, 28, 24, { id: 'fresh', on: 'held', how: 'left' }), chip('held back', 76, 50, { tone: 'orange', on: 'back' })],
  // Which mistakes it makes
  'One number cannot say what goes wrong.': [chip('90%', 32, 28, { tone: 'green', size: 12 }), model('question', 72, 28, 34, { on: 'what' })],
  'A confusion table counts, for every digit, what it was mistaken for.': [panel(50, 30, 64, 46, { tone: 'navy' }), text('read as  4   7   9', 54, 13, { size: 4.4, on: 'table' }), ...[['4', '46   0   7'], ['7', '1   49   0'], ['9', '2   1   47']].flatMap(([d, row], i) => [chip(d, 28, 24 + 11 * i, { tone: 'navy', size: 4, on: 'digit' }), text(row, 59, 24 + 11 * i, { size: 5, on: ['counts', 'digit', 'mistaken'][i] })])],
  'It might show that fours are often read as nines, which tells you what to fix.': [chip('4', 22, 28, { tone: 'navy', size: 15, on: 'fours' }), arrow(48, 28, 14, { tone: 'red', on: 'read', how: 'fade' }), chip('9', 74, 28, { tone: 'red', size: 15, on: 'nines' }), model('wrench', 90, 48, 16, { on: 'fix' })],
  // Something a little different
  'Move a digit by one pixel, and the score falls sharply, unless the training pictures were nudged around too.': [grid(SEVEN, 26, 28, 40, { go: [['move', { x: 31 }]] }), bar(78, 26, 13, 38, { up: true, tone: 'teal', go: [['falls', { v: 0.35 }], ['nudged', { v: 0.9 }]] }), text('score', 78, 50, { size: 4.2 })],
  'A model only copes with the kinds of change it has been shown.': [grid(SEVEN, 20, 24, 26), grid(SEVEN, 50, 27, 26, { id: 'two', on: 'change', from: { r: 12 } }), grid(SEVEN, 80, 24, 26, { id: 'three', on: 'shown', from: { r: 180 } }), model('check', 50, 49, 13, { on: 'change' }), model('cross', 80, 49, 12, { on: 'shown' })],
  // Plain memory
  'The simplest model keeps every picture and answers with the label of the closest match.': [grid(SEVEN, 18, 26, 24), model('shelf', 66, 27, 44, { on: 'keeps' }), panel(60, 27, 12, 14, { hollow: true, tone: 'orange', on: 'closest' }), chip('7', 18, 50, { tone: 'green', size: 7, on: 'label' })],
  'On this small set it is the most accurate, but it must store and search everything.': [model('shelf', 26, 26, 38), model('gold_star', 26, 52, 12, { on: 'accurate' }), model('shelf', 56, 26, 38, { id: 'more', on: 'store' }), model('shelf', 86, 26, 38, { id: 'more2', on: 'store' }), model('glass', 40, 32, 24, { on: 'search', go: [['everything', { x: 78 }]] })],

  // ---- line: Predicting a number
  'Some questions have a number for an answer.': [model('question', 28, 28, 34), arrow(50, 28, 10, { tone: 'orange', on: 'number' }), chip('42', 74, 28, { tone: 'orange', size: 13, on: 'answer' })],
  'What will this house cost?': [model('house', 34, 28, 40), model('coin', 72, 24, 24, { on: 'cost' }), text('?', 72, 47, { size: 9, on: 'cost' })],
  'How hot will tomorrow be?': [model('sun', 34, 28, 38), chip('31°?', 74, 28, { tone: 'red', size: 11, on: 'tomorrow' })],
  'Learning to answer with a number is called regression.': [model('house', 20, 20, 24), model('sun', 20, 46, 20), arrow(44, 30, 12, { tone: 'orange', on: 'number' }), text('250     31', 66, 20, { size: 7, on: 'number' }), chip('regression', 68, 42, { tone: 'purple', size: 7, on: 'regression', how: 'up' })],
  // One neuron
  'A single neuron does very little.': [dot(50, 28, 'teal', { size: 26 }), text('one neuron', 50, 51, { on: 'neuron' })],
  'It multiplies its input by a weight and adds a base amount.': [text('input', 13, 28, { size: 5 }), arrow(27, 28, 10, { tone: 'grey' }), dot(50, 28, 'teal', { size: 26 }), chip('× weight', 50, 22, { tone: 'orange', size: 4.2, on: 'multiplies' }), chip('+ base', 50, 35, { tone: 'purple', size: 4.2, on: 'adds' }), arrow(73, 28, 10, { tone: 'grey', on: 'amount', how: 'fade' }), text('answer', 89, 28, { size: 5, on: 'amount' })],
  'For a house, that means a price for each square metre, plus a starting price.': [model('house', 20, 24, 32), chip('80 × 3', 54, 18, { tone: 'orange', size: 6.5, on: 'metre' }), text('+', 72, 18, { on: 'plus', size: 7 }), chip('10', 83, 18, { tone: 'purple', size: 6.5, on: 'starting' }), model('ruler', 20, 48, 30, { on: 'square' }), chip('= 250', 66, 42, { tone: 'green', size: 8, on: 0.96 })],
  // A neuron draws a line
  'Because it only multiplies and adds, all its answers lie on one straight line.': [fit({ on: 'line', how: 'fade' }), ...cloud('teal', [[18, 44.3], [34, 36.2], [50, 28], [66, 19.8], [82, 11.7]], 'ans', { size: 4.5, on: 'answers' })],
  'Learning means tilting and sliding that line until it passes close to the dots.': [...homes(), fit({ from: { r: 12, y: 40 }, go: [['tilting', { r: -27 }], ['sliding', { y: 34 }], ['close', { y: 28 }]] })],
  // The error
  'For each house, the miss is the gap between the line and the dot.': [fit(), ...homes(), panel(42, 32.5, 7, 9, { hollow: true, tone: 'red', on: 'gap' }), chip('miss', 56, 46, { tone: 'red', on: 'miss' }), model('house', 86, 46, 14, { on: 0 })],
  'Square the misses and average them, and you have one number that says how wrong the line is.': [...[7, 10, 5, 13].map((s, i) => panel(12 + 13 * i, 28, s, s, { id: `sq${i}`, tone: 'red', on: 'square' })), arrow(66, 28, 9, { tone: 'orange', on: 'average', how: 'fade' }), chip('0.4', 84, 28, { tone: 'red', size: 9, on: 'number' })],
  'Squaring makes big misses count most.': [...bars([['miss 1', 0.12, 0, 'orange'], ['squared', 0.12, 'squaring', 'red'], ['miss 3', 0.34, 'big', 'orange'], ['squared', 1, 'most', 'red']], 20, 27, 20, 40, 12)],
  // Walking downhill
  'Ask a simple question for each number.': [model('knob', 32, 28, 34), model('question', 70, 28, 32, { on: 'question' })],
  'If I turn it up a little, does the error grow or shrink?': [model('knob', 30, 28, 34, { go: [['turn', { r: 20 }]] }), bar(74, 26, 13, 38, { up: true, tone: 'red', from: { v: 0.6 }, go: [['grow', { v: 0.75 }], ['shrink', { v: 0.45 }]] }), text('error', 74, 50, { size: 4.4 })],
  'Then turn it the way that shrinks the error.': [model('knob', 30, 28, 34, { from: { r: 20 }, go: [['way', { r: 55 }]] }), bar(74, 26, 13, 38, { up: true, tone: 'red', from: { v: 0.6 }, go: [['shrinks', { v: 0.25 }]] }), text('error', 74, 50, { size: 4.4 })],
  'Do this again and again.': [loop('valley', 38, 30, 56), model('round_again', 82, 26, 28, { on: 'again', go: [['again#2', { r: 180 }]] })],
  'It is called gradient descent.': [loop('valley', 50, 21, 50), chip('gradient descent', 50, 53, { tone: 'purple', size: 6, on: 'gradient', how: 'up' })],
  // The learning rate
  'How far should each step go?': [loop('valley', 38, 30, 54), model('ruler', 80, 20, 30, { on: 'far' }), text('?', 80, 40, { size: 11, tone: 'orange', on: 'step' })],
  'Too small, and it takes ages.': [model('snail', 36, 34, 32, { from: { x: 24 }, go: [['small', { x: 34 }]] }), model('hourglass', 78, 28, 34, { on: 'ages' })],
  'Too big, and it leaps over the lowest point and lands higher up than before, further each time, until the numbers explode.': [line(28, 34, 44, { turn: 45, tone: 'green', thick: 2 }), line(59, 34, 44, { id: 'up', turn: -45, tone: 'green', thick: 2 }), model('marble', 33, 32, 9, { go: [['leaps', { x: 57, y: 28 }], ['higher', { x: 24, y: 23 }], ['further', { x: 67, y: 18 }], ['until', { x: 14, y: 12 }], ['explode', { x: 76, y: 9 }]] }), loop('fire', 88, 26, 24, { on: 'explode' })],
  // Luck cannot be learned
  'Two houses of the same size can sell for different prices.': [model('house', 28, 24, 32), model('house', 72, 24, 32, { id: 'h2' }), chip('250', 28, 50, { tone: 'green', size: 7, on: 'sell' }), chip('310', 72, 50, { tone: 'orange', size: 7, on: 'different' })],
  'The size alone cannot explain that, so even a perfect line will miss a little.': [fit(), ...homes(), panel(42, 32.5, 7, 9, { hollow: true, tone: 'red', on: 'miss' }), panel(80, 12.5, 7, 7, { id: 'm2', hollow: true, tone: 'red', on: 'little' })],
  'A model that has no misses at all has probably memorised.': [...homes(), ...HOUSES.slice(1).map(([x, y], i) => { const [a, b] = HOUSES[i]; return line((x + a) / 2, (y + b) / 2, Math.hypot(x - a, y - b), { id: `j${i}`, turn: Math.atan2(y - b, x - a) * 180 / Math.PI, tone: 'red', on: 'misses', how: 'fade' }); }), model('shelf', 84, 42, 24, { on: 'memorised' })],

  // ---- boundary: Sorting into groups
  'Is this message spam or not?': [model('envelope', 34, 28, 40), chip('spam?', 76, 18, { tone: 'red', size: 6, on: 'spam' }), chip('fine?', 76, 38, { tone: 'green', size: 6, on: 'not' })],
  'Is this fruit ripe or not?': [model('apple', 34, 28, 36), chip('ripe?', 76, 18, { tone: 'green', size: 6, on: 'ripe' }), chip('not yet?', 76, 38, { tone: 'grey', size: 6, on: 'not' })],
  'Many questions ask which group something belongs to.': [panel(24, 32, 34, 40, { tone: 'blue', hollow: true, on: 'group' }), panel(76, 32, 34, 40, { id: 'p2', hollow: true, tone: 'orange', on: 'group' }), model('envelope', 50, 12, 16, { go: [['belongs', { x: 24, y: 24 }]] }), model('apple', 50, 40, 14, { on: 'something', go: [['belongs', { x: 76, y: 32 }]] })],
  'Learning to answer them is called classification.': [panel(24, 24, 30, 34, { tone: 'blue', hollow: true }), panel(76, 24, 30, 34, { id: 'p2', hollow: true, tone: 'orange' }), model('envelope', 24, 24, 18), model('apple', 76, 24, 16), chip('classification', 50, 52, { tone: 'purple', size: 6.5, on: 'classification', how: 'up' })],
  // The decision boundary
  'A classifier splits the picture into areas, one for each answer.': [...both(), border(70, { on: 'splits', how: 'fade' }), chip('blue', 14, 52, { tone: 'blue', on: 'one' }), chip('orange', 86, 54, { tone: 'orange', on: 'answer' })],
  'The border between them is called the decision boundary.': [...both(), border(70), chip('decision boundary', 62, 6, { tone: 'navy', on: 'decision' })],
  'Learning moves the border until the dots fall on the right sides.': [...both(), border(-10, { go: [['moves', { r: 30 }], ['until', { r: 55 }], ['right', { r: 70 }]] }), model('check', 91, 10, 14, { on: 'sides' })],
  // A chance, not a verdict
  'The network does not simply say blue or orange.': [loop('machine', 28, 30, 38), chip('blue!', 74, 18, { tone: 'blue', size: 7, on: 'blue' }), chip('orange!', 74, 40, { tone: 'orange', size: 7, on: 'orange' }), model('cross', 93, 29, 12, { on: 'orange' })],
  'It gives a chance, squeezed to lie between zero and one.': [loop('machine', 24, 30, 36), bar(70, 28, 44, 10, { tone: 'orange', on: 'chance', from: { v: 0.73 } }), text('0', 48, 41, { on: 'zero' }), text('1', 92, 41, { on: 'one' }), text('0.73', 70, 15, { size: 7, on: 'chance' })],
  'Close to the border it is unsure.': [...both(), border(70), dot(51, 27, 'purple', { size: 8, on: 'close' }), chip('0.5 ?', 62, 14, { tone: 'purple', on: 'unsure' })],
  'Far away it is confident.': [...both(), border(70), dot(93, 28, 'orange', { id: 'far', size: 8, on: 'far' }), chip('0.98', 84, 54, { tone: 'green', on: 'confident' })],
  // The XOR problem
  'Put one group in two opposite corners, and the other group in the other two.': corners().map((a) => ({ ...a, on: a.tone === 'blue' ? 'corners' : 'other', how: 'pop' })),
  'No straight line can split them.': [...corners(), border(0, { go: [['straight', { r: 60 }], ['line', { r: 120 }], ['split', { r: 160 }]] }), model('cross', 51, 30, 18, { on: 'them' })],
  'In nineteen sixty nine this small puzzle showed what a single layer cannot do.': [chip('1969', 24, 20, { tone: 'navy', size: 9, on: 'nineteen' }), model('puzzle', 56, 28, 28, { on: 'puzzle' }), dot(84, 22, 'teal', { size: 14, on: 'single' }), model('cross', 84, 22, 14, { on: 'cannot' }), text('one layer', 84, 40, { size: 4.2, on: 'layer' })],
  // Hidden units
  'Give the network a few neurons in the middle.': [...[18, 42].map((y, i) => dot(16, y, 'grey', { id: `i${i}`, size: 9 })), dot(84, 30, 'orange', { id: 'last', size: 11 }), ...[10, 30, 50].map((y, i) => dot(50, y, 'teal', { id: `h${i}`, size: 11, on: 'neurons' })), ...[10, 30, 50].map((y, i) => line(67, (y + 30) / 2, Math.hypot(26, 30 - y) - 2, { id: `w${i}`, thick: 0.6, tone: 'grey', turn: Math.atan2(30 - y, 34) * 180 / Math.PI, on: 'middle', how: 'fade' }))],
  'Each one draws its own line.': [...corners(), line(28, 30, 76, { id: 'l1', turn: 42, tone: 'teal', on: 'draws', from: { x: 40, y: 38 }, how: 'fade' }), line(62, 22, 76, { id: 'l2', turn: 42, tone: 'purple', on: 'own', how: 'fade' })],
  'The last neuron then combines them.': [...corners(), line(28, 30, 76, { id: 'l1', turn: 42, tone: 'teal', from: { x: 40, y: 38 } }), line(62, 22, 76, { id: 'l2', turn: 42, tone: 'purple' }), chip('blue lies between', 50, 30, { tone: 'blue', on: 'combines' })],
  'Two or three lines together can fence off a corner, or surround a ring.': [...cloud('blue', [[24, 26], [30, 32], [20, 35]], 'in', { size: 5 }), line(24, 17, 34, { id: 'a', tone: 'navy', on: 'two', how: 'fade' }), line(35, 31, 36, { id: 'b', turn: 62, tone: 'navy', on: 'three', how: 'fade' }), line(13, 31, 36, { id: 'c', turn: -62, tone: 'navy', on: 'lines', how: 'fade' }), ...cloud('blue', [[74, 28], [79, 31], [74, 34]], 'mid', { size: 5, on: 'surround' }), ...cloud('orange', [[60, 14], [76, 10], [92, 18], [94, 40], [78, 52], [60, 46]], 'ring', { size: 5, on: 'ring' })],
  // The bend
  'Lines added to lines only ever give another line.': [line(18, 28, 26, { id: 'a', turn: -30, tone: 'teal' }), text('+', 34, 28, { size: 9 }), line(50, 28, 26, { id: 'b', turn: 15, tone: 'purple', on: 'added' }), text('=', 66, 28, { size: 9, on: 'give' }), line(84, 28, 26, { id: 'c', turn: -12, tone: 'red', on: 'another' })],
  'So each hidden neuron bends its answer before passing it on.': [dot(20, 30, 'teal', { size: 18 }), arrow(38, 30, 10, { tone: 'grey' }), line(58, 40, 22, { id: 'flat', tone: 'orange', thick: 1.8, on: 'bends', how: 'fade' }), line(76, 30, 28, { id: 'rise', turn: -46, tone: 'orange', thick: 1.8, on: 'bends', how: 'fade' })],
  'This bend is called the activation function.': [line(38, 34, 26, { id: 'flat', tone: 'orange', thick: 1.8 }), line(59.5, 24, 29, { id: 'rise', turn: -46, tone: 'orange', thick: 1.8 }), chip('activation function', 50, 50, { tone: 'purple', size: 5.6, on: 'activation', how: 'up' })],
  'Without it, extra layers would be useless.': [model('layers', 30, 28, 38), arrow(56, 28, 9, { tone: 'grey' }), line(80, 28, 28, { turn: -20, tone: 'red', on: 'extra' }), chip('still one line', 80, 48, { tone: 'red', size: 4.2, on: 'useless' })],
  // More layers
  'A second layer builds on the shapes made by the first.': [...[14, 30, 46].map((y, i) => dot(26, y, 'teal', { id: `h${i}`, size: 10 })), ...[22, 38].map((y, i) => dot(62, y, 'purple', { id: `s${i}`, size: 10, on: 'second' })), ...[14, 30, 46].flatMap((y, i) => [22, 38].map((z, j) => line(44, (y + z) / 2, Math.hypot(26, z - y), { id: `w${i}${j}`, thick: 0.6, tone: 'grey', turn: Math.atan2(z - y, 36) * 180 / Math.PI, on: 'builds', how: 'fade' }))), model('puzzle', 86, 30, 18, { on: 'shapes' })],
  'Winding patterns need this.': [...Array.from({ length: 11 }, (_, i) => dot(12 + 7.6 * i, 22 + 11 * Math.sin(i * 0.95), 'blue', { id: `u${i}`, size: 4.4 })), ...Array.from({ length: 11 }, (_, i) => dot(12 + 7.6 * i, 40 + 11 * Math.sin(i * 0.95), 'orange', { id: `v${i}`, size: 4.4 }))],
  'But more layers have more weights to learn, need more examples, and can be harder to train.': [model('layers', 20, 26, 30), ...[0, 1, 2, 3].map((i) => model('knob', 44 + 8 * (i % 2), 20 + 10 * Math.floor(i / 2), 9, { id: `k${i}`, on: 'weights' })), ...['photo_cat', 'photo_dog', 'photo_cat_grey'].map((n, i) => model(n, 64 + 5 * i, 20 + 5 * i, 14, { on: 'examples' })), model('hourglass', 90, 26, 26, { on: 'harder' })],

  // ---- flowers: A famous little data set
  'In nineteen thirty six, three kinds of iris were measured, fifty flowers of each.': [chip('1936', 13, 9, { tone: 'navy', on: 'nineteen' }), ...['iris_big', 'iris_mid', 'iris_small'].flatMap((n, i) => [model(n, 24 + 26 * i, 28, 32, { on: ['three', 'kinds', 'iris'][i], how: 'up' }), chip('50', 24 + 26 * i, 52, { tone: ['purple', 'blue', 'pink'][i], on: 'fifty' })]), model('ruler', 50, 6, 30, { on: 'measured' })],
  'Students of statistics and AI have practised on these one hundred and fifty flowers ever since.': [model('child', 18, 32, 32, { how: 'left' }), loop('machine', 46, 34, 28, { on: 'AI' }), ...['iris_big', 'iris_mid', 'iris_small'].map((n, i) => model(n, 68 + 11 * i, 26, 24)), chip('150', 79, 50, { tone: 'orange', size: 6, on: 'hundred' })],
  // Features
  'The model never sees a flower.': [model('iris_mid', 24, 28, 38), loop('machine', 74, 30, 40), model('eye', 48, 14, 16), model('cross', 48, 14, 14, { on: 'never' })],
  'It sees four numbers, the length and width of two kinds of leaf.': [model('iris_mid', 20, 28, 38), model('ruler', 20, 8, 24, { on: 'length' }), ...chips([['4.7', 'numbers'], ['1.4', 'length'], ['6.1', 'width'], ['2.9', 'leaf']], 45, 28, 13, { tone: 'orange', size: 5 })],
  'The numbers you choose to describe something are called its features.': [model('iris_mid', 18, 24, 32), ...chips([['4.7'], ['1.4'], ['6.1'], ['2.9']], 43, 20, 13, { tone: 'orange', size: 5 }), chip('features', 62, 44, { tone: 'purple', size: 7.5, on: 'features', how: 'up' })],
  // Good and bad features
  'Measured by their petals, the three kinds stand almost apart.': [text('by petals', 50, 6), ...cloud('pink', [[14, 24], [20, 30], [16, 36], [23, 38]], 'a', { size: 5 }), ...cloud('blue', [[44, 24], [50, 31], [54, 24], [47, 38]], 'b', { size: 5 }), ...cloud('purple', [[76, 24], [82, 32], [86, 24], [79, 40]], 'c', { size: 5 }), ...[33, 65].map((x, i) => line(x, 32, 34, { id: `cut${i}`, turn: 90, tone: 'grey', on: 'apart', how: 'fade' }))],
  'Measured by their sepals, two of them are mixed up.': [text('by sepals', 50, 6), ...cloud('pink', [[14, 24], [20, 30], [16, 36], [23, 38]], 'a', { size: 5 }), ...cloud('blue', [[56, 24], [68, 31], [62, 38], [74, 27]], 'b', { size: 5 }), ...cloud('purple', [[60, 30], [66, 22], [72, 38], [57, 41]], 'c', { size: 5 }), panel(65, 32, 30, 32, { hollow: true, tone: 'red', on: 'mixed' })],
  'No model can separate what the measurements do not.': [...cloud('blue', [[28, 22], [40, 29], [34, 36], [46, 25]], 'b', { size: 5 }), ...cloud('purple', [[32, 28], [38, 20], [44, 36], [29, 39]], 'c', { size: 5 }), line(37, 30, 48, { turn: 50, tone: 'navy', on: 'separate', from: { r: 0 }, go: [['measurements', { r: 60 }]] }), model('cross', 78, 28, 26, { on: 'not' })],
  // More than two answers
  'With three kinds, the network has three outputs, one score for each.': [loop('machine', 24, 30, 36), ...['iris_small', 'iris_mid', 'iris_big'].flatMap((n, i) => [model(n, 60, 11 + 18 * i, 15, { on: ['three', 'network', 'outputs'][i] }), text(['0.4', '3.1', '1.2'][i], 80, 11 + 18 * i, { size: 6.5, on: 'score' })])],
  'The scores are turned into chances that add up to one.': [text('0.4    3.1    1.2', 50, 9, { size: 6 }), arrow(50, 20, 8, { turn: 90, tone: 'orange', on: 'turned' }), ...bars([['5%', 0.06, 'chances', 'pink'], ['82%', 0.82, 'chances', 'blue'], ['13%', 0.13, 'chances', 'purple']], 28, 38, 22, 22, 13)],
  'This step is called softmax.': [text('0.4   3.1   1.2', 22, 28, { size: 5 }), arrow(50, 28, 12, { tone: 'orange' }), text('5%  82%  13%', 79, 28, { size: 5 }), chip('softmax', 50, 46, { tone: 'purple', size: 7, on: 'softmax', how: 'up' })],
  'The largest chance is the answer.': [...bars([['5%', 0.06, undefined, 'pink'], ['82%', 0.82, undefined, 'blue'], ['13%', 0.13, undefined, 'purple']], 20, 28, 18, 32, 11), panel(38, 31, 16, 46, { hollow: true, tone: 'orange', on: 'largest' }), model('iris_mid', 80, 28, 34, { on: 'answer' })],
  // Holding some back
  'A hundred flowers are used for training, and fifty are locked away.': [model('iris_big', 14, 24, 24), model('iris_mid', 26, 24, 24), model('iris_small', 38, 24, 24), chip('100 to train', 26, 48, { tone: 'teal', on: 'training' }), model('safe', 78, 26, 30, { on: 'locked', how: 'right' }), chip('50 locked', 78, 50, { tone: 'orange', on: 'locked' })],
  'Only the locked away flowers show whether the model learned about irises, or only about those hundred.': [model('safe', 24, 34, 28), model('iris_mid', 24, 16, 22, { on: 'flowers', how: 'up' }), arrow(46, 28, 10, { tone: 'orange', on: 'show' }), loop('machine', 74, 26, 36, { on: 'model' }), chip('learned?', 74, 50, { tone: 'green', on: 'learned' })],
  // Same scale for all
  'One leaf is seven centimetres long, another is a few millimetres wide.': [bar(50, 18, 76, 9, { tone: 'green', on: 'seven' }), text('7 cm', 50, 28, { on: 'centimetres' }), bar(18, 40, 6, 9, { id: 'thin', tone: 'purple', on: 'few' }), text('3 mm', 32, 40, { on: 'millimetres' })],
  'If a feature has big numbers, it shouts down the others.': [model('speaker', 26, 26, 38, { on: 'big' }), text('7000', 66, 18, { size: 11, tone: 'red', on: 'shouts' }), text('0.3', 82, 40, { size: 4.4, on: 'others' })],
  'So each one is first stretched to the same range.': [bar(50, 18, 70, 9, { id: 'long', tone: 'green', from: { v: 1 } }), bar(50, 38, 70, 9, { id: 'thin2', tone: 'purple', from: { v: 0.08 }, go: [['stretched', { v: 1 }]] }), text('0', 15, 50, { on: 'range' }), text('1', 85, 50, { on: 'range' })],

  // ---- clusters: Learning without labels
  'So far somebody always knew the right answers.': [model('photo_cat', 26, 24, 28), chip('cat', 26, 48, { tone: 'green' }), model('photo_dog', 60, 24, 28), chip('dog', 60, 48, { tone: 'green' }), model('check', 86, 28, 18, { on: 'right' })],
  'Often nobody does.': [model('photo_cat', 26, 24, 28), chip('?', 26, 48, { tone: 'grey' }), model('photo_dog', 60, 24, 28), chip('?', 60, 48, { id: 'q2', tone: 'grey' }), model('question', 86, 28, 22, { on: 'nobody' })],
  'A shop has thousands of customers, and no list of what types there are.': [model('shop', 20, 28, 32), model('shopper', 47, 30, 26, { on: 'thousands', how: 'right' }), model('child', 62, 32, 22, { on: 'customers', how: 'right' }), model('writer', 76, 30, 26, { on: 'customers', how: 'right' }), model('exam', 91, 14, 18, { on: 'list' }), model('cross', 91, 14, 13, { on: 'types' })],
  'Finding structure without answers is called unsupervised learning.': [...groups('grey', { off: 'answers' }), ...groups(null, { on: 'answers', how: 'fade' }).map((a) => ({ ...a, id: `c${a.id}` })), chip('unsupervised', 82, 42, { tone: 'purple', size: 4.6, on: 'unsupervised', how: 'up' })],
  // A centre for each group
  'Decide how many groups to look for, say three.': [...groups('grey'), chip('3', 90, 48, { tone: 'orange', size: 10, on: 'three' })],
  'Drop three centres among the dots.': [...groups('grey'), ...[[40, 26], [58, 20], [48, 34]].map(([x, y], i) => model('flag', x, y, 14, { id: `flag${i}`, on: ['drop', 'three', 'centres'][i], how: 'down' }))],
  'Their first places are guesses, and are usually wrong.': [...groups('grey'), ...[[40, 26], [58, 20], [48, 34]].map(([x, y], i) => model('flag', x, y, 14, { id: `flag${i}` })), model('question', 90, 44, 20, { on: 'guesses' })],
  // Join, then move
  'Two steps repeat.': [chip('1  join', 24, 28, { tone: 'teal', size: 6 }), chip('2  move', 76, 28, { tone: 'orange', size: 6 }), model('round_again', 50, 28, 26, { on: 'repeat', go: [['repeat', { r: 180 }]] })],
  'First every dot joins the nearest centre.': [...groups('grey', { off: 'joins' }), ...groups(null, { on: 'joins', how: 'fade' }).map((a) => ({ ...a, id: `c${a.id}` })), ...[[36, 26], [64, 22], [50, 34]].map(([x, y], i) => model('flag', x, y, 14, { id: `flag${i}` }))],
  'Then every centre moves to the middle of the dots that joined it.': [...groups(null).map((a) => ({ ...a, id: `c${a.id}` })), ...CENTRES.map(([x, y], i) => model('flag', x, y, 14, { id: `flag${i}`, from: { x: [36, 64, 50][i], y: [26, 22, 34][i] }, go: [['moves', { x, y }]] }))],
  'After a few rounds nothing changes, and it stops.': [...groups(null).map((a) => ({ ...a, id: `c${a.id}` })), ...CENTRES.map(([x, y], i) => model('flag', x, y, 14, { id: `flag${i}` })), model('stop', 90, 42, 22, { on: 'stops' })],
  'This is called k-means.': [...groups(null).map((a) => ({ ...a, id: `c${a.id}` })), ...CENTRES.map(([x, y], i) => model('flag', x, y, 14, { id: `flag${i}` })), chip('k-means', 82, 46, { tone: 'purple', size: 6.5, on: 'k-means' })],
  // Getting stuck
  'Sometimes two centres start in the same group and share it, while another centre must cover two groups.': [...groups('grey'), model('flag', 18, 16, 13, { id: 'flag0', on: 'centres' }), model('flag', 30, 18, 13, { id: 'flag1', on: 'centres' }), panel(24, 18, 28, 26, { hollow: true, tone: 'red', on: 'share' }), model('flag', 66, 32, 13, { id: 'flag2', on: 'another' }), panel(66, 31, 50, 52, { id: 'wide', hollow: true, tone: 'red', on: 'cover' })],
  'Nothing pushes them apart.': [...groups('grey'), model('flag', 18, 16, 13, { id: 'flag0' }), model('flag', 30, 18, 13, { id: 'flag1' }), model('flag', 66, 32, 13, { id: 'flag2' }), model('padlock', 24, 40, 16, { on: 'nothing' })],
  'The answer is settled, but poor.': [...groups('grey'), model('flag', 18, 16, 13, { id: 'flag0' }), model('flag', 30, 18, 13, { id: 'flag1' }), model('flag', 66, 32, 13, { id: 'flag2' }), model('sad', 90, 44, 18, { on: 'poor' })],
  'So people run it many times and keep the best.': [...bars([['run 1', 0.45, 'run'], ['run 2', 0.95, 'many', 'green'], ['run 3', 0.6, 'times']], 24, 28, 19, 36, 12), model('gold_star', 84, 26, 24, { on: 'best' })],
  // How many groups
  'More centres always bring the dots closer to one.': [text('distance to the centre', 50, 6, { size: 4.2 }), ...bars([['1', 1, 0, 'orange'], ['2', 0.6, 'centres', 'orange'], ['3', 0.25, 'bring', 'orange'], ['4', 0.2, 'closer', 'orange'], ['5', 0.17, 'one', 'orange']], 18, 30, 16, 36, 9)],
  'With a centre on every dot the distance is zero, and you have learned nothing.': [...groups('grey'), ...GROUPS.flatMap(([, p]) => p).map(([x, y], i) => model('flag', x + 1, y - 4, 8, { id: `all${i}`, on: 'every' })), chip('0', 90, 32, { tone: 'red', size: 8, on: 'zero' }), model('cross', 90, 48, 14, { on: 'nothing' })],
  'Look for the elbow, the point after which more centres hardly help.': [...bars([['1', 1, undefined, 'orange'], ['2', 0.6, undefined, 'orange'], ['3', 0.25, undefined, 'orange'], ['4', 0.2, undefined, 'orange'], ['5', 0.17, undefined, 'orange']], 18, 30, 16, 36, 9), panel(50, 33, 14, 48, { hollow: true, tone: 'purple', on: 'elbow' }), chip('the elbow', 62, 12, { tone: 'purple', on: 'point' })],
  // What the groups mean
  'The method finds groups, not reasons.': [...groups(null).map((a) => ({ ...a, id: `c${a.id}` })), model('question', 90, 42, 22, { on: 'reasons' })],
  'It is for a person to look at a group and say, these are the weekend shoppers.': [model('writer', 16, 32, 32), model('glass', 38, 26, 20, { on: 'look' }), ...[56, 70, 84].map((x, i) => model('shopper', x, 27, 24, { id: `sh${i}`, on: 'group' })), chip('weekend shoppers', 70, 51, { tone: 'green', on: 'weekend', how: 'up' })],
  'Sometimes a group means nothing at all, and that is an answer too.': [panel(34, 28, 44, 36, { hollow: true, tone: 'grey' }), ...cloud('grey', [[20, 20], [34, 34], [46, 18], [28, 38], [42, 28]], 'r', { size: 5 }), text('?', 70, 28, { size: 12, on: 'nothing' }), model('check', 86, 28, 18, { on: 'answer' })],
};
