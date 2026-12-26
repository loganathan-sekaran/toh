// Which network when? One scene for each sentence.
const { arrow, bar, bars, chip, chips, dot, grid, line, loop, model, models, panel, pico, text } = require('./kit');

const SEVEN = ['00000000', '01111110', '00000110', '00001100', '00011000', '00110000', '00110000', '00000000'];
const window3 = (more) => panel(37, 17, 15, 15, { id: 'window', hollow: true, tone: 'orange', ...more });
// a row of units that pass a memory on
const steps = (words, on) => words.flatMap((w, i) => [chip(w, 14 + 24 * i, 46, { id: `in${i}`, tone: 'grey', on: on && on[i] }), dot(14 + 24 * i, 24, 'teal', { id: `unit${i}`, size: 11, on: on && on[i] }), ...(i < words.length - 1 ? [arrow(26 + 24 * i, 24, 11, { id: `pass${i}`, tone: 'orange', on: on && on[i + 1], how: 'fade' })] : [])]);

module.exports = {
  // Why there are different networks
  'Every network is a chain of simple steps with weights.': [loop('networks', 28, 30, 50), ...chips([['step', 'chain'], ['step', 'simple'], ['step', 'steps']], 58, 18, 16.5, { tone: 'teal', size: 4.2 }), model('knob', 76, 42, 24, { on: 'weights', go: [[0.95, { r: 70 }]] })],
  'What differs is how the steps are wired together, and the wiring is chosen to match the shape of the data.': [
    loop('networks', 28, 28, 44), line(28, 54, 40, { tone: 'orange', on: 'wired', how: 'fade' }), text('wiring', 28, 57, { size: 3.8, on: 'wired' }),
    model('puzzle', 74, 28, 30, { on: 'match', how: 'right' }), chip('fits the data', 74, 51, { tone: 'green', on: 'shape', how: 'up' })],
  'Some names describe the wiring.': [loop('networks', 28, 28, 44), ...chips([['dense', 'names'], ['recurrent', 'describe'], ['transformer', 'wiring']], 74, 14, 0, { tone: 'blue' }).map((a, i) => ({ ...a, y: 14 + 15 * i }))],
  'Others, like autoencoder, describe the job a network is trained to do.': [model('funnel', 26, 28, 32), chip('autoencoder', 72, 18, { tone: 'purple', on: 'autoencoder' }), model('wrench', 57, 41, 18, { on: 'job' }), chip('copies itself', 82, 41, { tone: 'green', size: 4, on: 'trained' })],
  // Dense network
  'In a dense network every input is connected to every unit.': [loop('networks', 50, 26, 54), chip('inputs', 14, 26, { tone: 'orange', on: 'input' }), chip('units', 50, 55, { tone: 'teal', size: 4, on: 'unit' })],
  'It assumes nothing about how the inputs are laid out, so it suits plain rows of numbers, such as the size and age of a house.': [
    loop('networks', 80, 28, 34), model('house', 20, 20, 30, { on: 0 }), chip('size 80', 48, 14, { tone: 'orange', on: 'size' }), chip('age 12', 48, 30, { tone: 'orange', on: 'age' }), text('80   12   3   1', 34, 50, { size: 6, on: 'rows' })],
  'It is the usual first thing to try.': [loop('networks', 34, 30, 46), chip('1', 66, 20, { tone: 'navy', size: 9, on: 'first' }), model('check', 80, 36, 24, { on: 'try' })],
  // Convolutional network
  'A convolutional network slides small filters over its input.': [grid(SEVEN, 50, 30, 46), window3({ x: 36, on: 'slides', go: [['small', { x: 48 }], ['filters', { x: 62 }], ['over', { x: 62, y: 29 }], ['input', { x: 42, y: 40 }]] })],
  'One filter finds its pattern wherever it appears.': [grid(SEVEN, 26, 30, 42), grid(SEVEN, 76, 34, 42, { id: 'moved', on: 'wherever', how: 'right' }), window3({ x: 32, y: 30 }), panel(82, 34, 15, 15, { id: 'window2', hollow: true, tone: 'orange', on: 'appears' })],
  'Choose it for pictures, and for anything laid out on a grid where nearby points belong together.': [model('photo_cat', 24, 28, 34, { on: 'pictures' }), grid(SEVEN, 74, 28, 38, { on: 'grid', how: 'right' }), panel(76, 25, 11, 11, { hollow: true, tone: 'orange', on: 'nearby' }), chip('neighbours', 74, 54, { tone: 'orange', on: 'together', how: 'up' })],
  // Recurrent network
  'A recurrent network reads its input one piece at a time and carries a memory along.': steps(['one', 'piece', 'at a', 'time'], ['reads', 'piece', 'carries', 'memory']),
  'The same weights are used at every step, so the input can be any length.': [...steps(['1', '2', '3', '4']), ...[0, 1, 2, 3].map((i) => model('knob', 14 + 24 * i, 24, 10, { id: `same${i}`, on: 'weights' })), text('. . .', 86, 36, { size: 6, on: 'any' })],
  'Choose it for sequences: sound, moves in a game, or short pieces of text.': [model('speaker', 18, 28, 32, { on: 'sound' }), model('gamepad', 50, 28, 30, { on: 'game' }), chip('once upon', 82, 28, { tone: 'purple', size: 5, on: 'text' }), arrow(50, 54, 80, { tone: 'orange', on: 'sequences', how: 'left' })],
  // Attention and transformers
  'Attention lets every piece of the input look directly at every other piece, and decide which ones matter.': [loop('attention', 50, 30, 58, { rate: 1 }), model('eye', 16, 14, 18, { on: 'look' }), model('gold_star', 86, 16, 14, { on: 'matter' })],
  'Networks built on it are called transformers.': [loop('attention', 28, 20, 34), model('layers', 70, 26, 38, { on: 'built', how: 'down' }), chip('transformer', 70, 53, { tone: 'purple', on: 'transformers', how: 'up' })],
  'They are the choice for language, and are what large language models are made of.': [model('layers', 28, 28, 38), chip('transformer', 28, 53, { tone: 'purple' }), model('phone', 74, 28, 44, { on: 'language', how: 'right' })],
  // Autoencoder
  'An autoencoder squeezes its input into a few numbers and then rebuilds it.': [model('photo_cat', 14, 28, 24), loop('squeeze', 50, 28, 38), chip('3  7', 50, 53, { tone: 'orange', on: 'numbers' }), model('photo_cat', 86, 28, 24, { id: 'copy', on: 'rebuilds', how: 'fade' })],
  'It needs no labels.': [model('photo_cat', 34, 28, 36), chip('cat', 74, 28, { tone: 'grey', size: 9 }), model('cross', 74, 28, 26, { on: 'no' })],
  'Choose it to compress data, to remove noise, or to spot something unusual, because unusual things rebuild badly.': [model('funnel', 18, 24, 26, { on: 'compress' }), model('photo_dog', 50, 24, 27, { on: 'noise' }), model('gear_cracked', 82, 24, 27, { on: 'unusual' }), ...chips([['compress', 'compress'], ['clean', 'noise'], ['alarm', 'unusual', { tone: 'red' }]], 18, 48, 32, { tone: 'teal' })],
  // Generative networks
  'Some networks make new things.': [loop('machine', 32, 32, 44), model('gold_star', 74, 16, 20, { on: 'make', how: 'fade' }), model('photo_dog_white', 80, 40, 24, { on: 'new', how: 'fade' })],
  'In a generative adversarial network, one network produces fakes and another tries to catch them, and each improves the other.': [model('forger', 22, 28, 40, { on: 'one', how: 'left' }), model('coin', 50, 28, 18, { on: 'fakes' }), model('detective', 78, 28, 40, { on: 'another', how: 'right' }), model('round_again', 50, 51, 15, { on: 'improves', go: [['other', { r: 180 }]] })],
  'Choose a generative network to create pictures, sound or text.': [model('photo_cat_grey', 18, 28, 30, { on: 'pictures' }), model('speaker', 50, 28, 32, { on: 'sound' }), model('notebook', 82, 28, 32, { on: 'text' })],
  // When not to use a network
  'A network is not always the answer.': [loop('networks', 40, 28, 48), model('question', 80, 28, 34, { on: 'not' })],
  'If the problem is small and fixed, a lookup table can be better.': [model('notebook', 30, 28, 42, { on: 'lookup', how: 'left' }), chip('small and fixed', 72, 20, { tone: 'blue', on: 'small' }), model('check', 72, 42, 20, { on: 'better' })],
  'If you have little data, comparing with stored examples can be better.': [model('photo_cat_grey', 20, 28, 26, { on: 0 }), text('?', 42, 28, { size: 10, tone: 'orange', on: 'comparing' }), model('shelf', 72, 26, 42, { on: 'stored', how: 'right' }), model('check', 72, 53, 12, { on: 'better' })],
  'Start simple, and add power only when the simple way fails.': [...[['simple', 0.3], ['more', 0.6], ['most', 1]].flatMap(([n, v], i) => [bar(28 + 22 * i, 28, 13, 38, { id: `p${i}`, up: true, tone: 'teal', on: ['start', 'add', 'fails'][i], from: { v } }), text(n, 28 + 22 * i, 53, { size: 4, on: ['start', 'add', 'fails'][i] })]), model('cross', 28, 14, 13, { on: 'fails' })],
  // How to choose
  'Ask what the data looks like.': [pico('think', 26, 30, 40), model('question', 56, 26, 26), model('glass', 80, 30, 30, { on: 'looks', how: 'right' })],
  'Rows of numbers: dense.': [text('80  12  3  1', 26, 28, { size: 6, on: 'rows' }), arrow(52, 28, 10, { tone: 'orange', on: 'numbers', how: 'fade' }), loop('networks', 78, 28, 36, { on: 'dense' })],
  'Pictures: convolutional.': [model('photo_cat', 24, 28, 32), arrow(52, 28, 10, { tone: 'orange' }), loop('digits', 78, 28, 38, { on: 'convolutional' })],
  'Sequences: recurrent, or a transformer if there is a lot of data.': [chip('a > b > c', 18, 28, { tone: 'purple', size: 5 }), arrow(40, 28, 10, { tone: 'orange' }), chip('recurrent', 70, 14, { tone: 'teal', size: 5.5, on: 'recurrent' }), model('layers', 62, 42, 22, { on: 'transformer' }), model('server', 86, 42, 22, { on: 'lot' })],
  'Then ask what the job is.': [pico('think', 30, 30, 40), model('wrench', 72, 28, 34, { on: 'job', how: 'right' })],
  'Spotting the unusual with no labels: an autoencoder.': [model('gear', 16, 20, 20), model('gear', 34, 20, 20, { id: 'gear2' }), model('gear_cracked', 25, 42, 20, { on: 'unusual' }), arrow(52, 30, 10, { tone: 'orange', on: 'labels', how: 'fade' }), loop('squeeze', 80, 28, 34, { on: 'autoencoder' })],
  'Making new things: a generative network.': [model('gold_star', 24, 28, 30, { on: 'new' }), arrow(52, 28, 10, { tone: 'orange' }), model('forger', 80, 30, 38, { on: 'generative', how: 'right' })],
  'Then measure, and compare with something simpler.': [model('ruler', 50, 12, 50, { on: 'measure', how: 'down' }), ...bars([['yours', 0.8, 'compare'], ['simpler', 0.7, 'simpler', 'orange']], 38, 36, 24, 26, 14)],
};
