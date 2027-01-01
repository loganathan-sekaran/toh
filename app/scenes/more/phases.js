// The phases of training: one scene for each sentence of the lesson and of its deeper ideas.
const { arrow, bar, bars, chip, chips, line, loop, model, models, text } = require('../kit');

// Two losses, epoch after epoch: standing bars in pairs, training in blue and validation in orange.
const pairs = (list, cue) => list.flatMap(([a, b], i) => [
  bar(20 + 20 * i, 28, 6, 34, { id: `t${i}`, up: true, tone: 'blue', on: cue, from: { v: a } }),
  bar(27 + 20 * i, 28, 6, 34, { id: `v${i}`, up: true, tone: 'orange', on: cue, from: { v: b } })]);
const legend = [chip('training', 30, 52, { id: 'lt', tone: 'blue', size: 4.2 }), chip('validation', 68, 52, { id: 'lv', tone: 'orange', size: 4.2 })];

module.exports = {
  // Three sets, three jobs
  'The examples are split before anything else.': [model('cards', 22, 28, 32), model('scissors', 48, 28, 22, { on: 'split' }), ...models([['cards', 'split'], ['cards', 'split'], ['cards', 'split']], 67, 28, 13.5, 12)],
  'The training set is what the model learns from.': [chip('training set', 26, 14, { tone: 'blue', size: 5.4, on: 'training' }), model('cards', 26, 34, 28), arrow(48, 32, 12, { tone: 'orange', on: 'learns' }), loop('machine', 76, 32, 40)],
  'The validation set checks the model while you can still change things.': [chip('validation set', 28, 14, { tone: 'orange', size: 5.4, on: 'validation' }), loop('machine', 24, 36, 30), model('glass', 57, 34, 22, { on: 'checks' }), model('knob', 85, 34, 22, { on: 'change' })],
  'The test set stays locked until the very end.': [chip('test set', 28, 14, { tone: 'purple', size: 5.4, on: 'test' }), model('exam', 28, 36, 28), model('padlock', 56, 32, 28, { on: 'locked' }), model('flag', 84, 30, 28, { on: 'end' })],
  // How to split
  'A common split is seventy parts of a hundred for training, fifteen for validation and fifteen for the test.': bars([['training', 0.7, 'training', 'blue'], ['validation', 0.15, 'validation', 'orange'], ['test', 0.15, 'test', 'purple']], 26, 26, 24, 34, 12),
  'Mix the examples first, so that every part is alike.': [model('cards', 18, 28, 26), model('round_again', 44, 28, 20, { on: 'mix' }), ...models([['cards', 'every'], ['cards', 'every'], ['cards', 'every']], 64, 26, 13, 12), chip('alike', 77, 44, { tone: 'green', on: 'alike' })],
  'If they follow time, such as prices, do not mix them.': [model('clock', 22, 28, 30, { on: 'time' }), model('coin', 50, 28, 22, { on: 'prices' }), model('round_again', 80, 28, 24, { on: 'not' }), model('cross', 80, 28, 18, { id: 'no', on: 'mix' })],
  'Then test on the newest ones.': [line(48, 28, 74, { tone: 'grey', thick: 1.2 }), ...chips([['old', undefined], ['older', undefined]].reverse(), 18, 28, 24, { tone: 'blue' }), chip('newest', 80, 28, { tone: 'purple', size: 5.6, on: 'newest' })],
  // Batch
  'Say you have a thousand photos for training.': [model('library', 30, 28, 40, { on: 'photos' }), chip('1,000 photos', 74, 28, { tone: 'blue', size: 6.4, on: 'thousand' })],
  'The model does not look at all of them before it learns something.': [model('library', 24, 28, 38, { on: 'all' }), loop('machine', 76, 30, 38), model('cross', 48, 28, 16, { on: 'before' })],
  'It takes a handful, say a hundred photos, and learns from these first.': [model('cards', 22, 30, 24, { on: 'handful' }), chip('100', 22, 11, { tone: 'orange', size: 7, on: 'hundred' }), arrow(46, 30, 12, { tone: 'orange', on: 'learns' }), loop('machine', 76, 30, 40)],
  'Such a handful is called a batch.': [model('cards', 50, 24, 32), chip('a batch', 50, 50, { tone: 'navy', size: 6.4, on: 'batch', how: 'up' })],
  'So a thousand photos make ten batches of a hundred.': [...Array.from({ length: 10 }, (_, i) => chip('100', 14 + 18 * (i % 5), 18 + 20 * Math.floor(i / 5), { id: `b${i}`, tone: 'orange', size: 6, on: 'ten' }))],
  // Iteration
  'One batch goes in, the model guesses, and its weights are corrected once.': [loop('batches', 50, 24, 86), ...chips([['guess', 'guesses', { tone: 'blue' }], ['correct', 'corrected', { tone: 'green' }]], 34, 50, 32, { size: 5.4 })],
  'That is one iteration.': [chip('1 batch', 20, 28, { tone: 'orange', size: 6 }), arrow(39, 28, 7, { tone: 'grey' }), chip('1 correction', 66, 28, { tone: 'green', size: 6 }), chip('1 iteration', 50, 49, { tone: 'navy', size: 6, on: 'iteration', how: 'up' })],
  'The first hundred photos are iteration one, and the next hundred are iteration two.': [chip('photos 1 to 100', 28, 17, { tone: 'orange', size: 5, on: 'first' }), chip('iteration 1', 76, 17, { tone: 'navy', size: 5, on: 'one' }), chip('photos 101 to 200', 28, 39, { id: 'p2', tone: 'orange', size: 5, on: 'next' }), chip('iteration 2', 76, 39, { tone: 'navy', size: 5, on: 'two' })],
  'After ten iterations, all the thousand photos were used.': [chip('10 iterations', 27, 28, { tone: 'navy', size: 6, on: 'ten' }), arrow(54, 28, 8, { tone: 'grey', on: 'all' }), chip('1,000 photos', 78, 28, { tone: 'blue', size: 5.4, on: 'thousand' })],
  // Epoch
  'When every photo was used once, one epoch is over.': [loop('batches', 50, 24, 86), chip('1 epoch', 50, 50, { tone: 'navy', size: 6.4, on: 'epoch', how: 'up' })],
  'Here that takes ten iterations.': [...Array.from({ length: 10 }, (_, i) => chip(String(i + 1), 14 + 18 * (i % 5), 18 + 20 * Math.floor(i / 5), { id: `i${i}`, tone: 'navy', size: 6.4, on: 'ten' }))],
  'One look is rarely enough, so the model goes through all the photos again.': [model('cards', 24, 28, 28), model('round_again', 52, 28, 22, { on: 'again' }), loop('machine', 82, 30, 30, { on: 'model' })],
  'After five epochs it has seen each photo five times, and its weights were corrected fifty times.': [chip('5 epochs', 18, 26, { tone: 'navy', size: 5.4, on: 'five' }), text('×', 36, 26, { size: 8, on: 'seen' }), chip('10', 48, 26, { tone: 'orange', size: 7, on: 'seen' }), text('=', 61, 26, { size: 8, on: 'corrected' }), chip('50', 76, 26, { tone: 'green', size: 7, on: 'fifty' }), text('corrections', 76, 42, { size: 4.8, on: 'fifty' })],
  // Inside one iteration
  'Every iteration has the same four steps.': [...[1, 2, 3, 4].map((n) => chip(String(n), 8 + 17 * n, 28, { id: `n${n}`, tone: ['blue', 'orange', 'purple', 'green'][n - 1], size: 9, on: 'four' }))],
  'The model guesses.': [loop('guessing', 50, 28, 94)],
  'The loss says how wrong the guesses are.': [chip('cat?', 22, 28, { tone: 'blue', size: 7 }), model('cross', 48, 28, 20, { on: 'wrong' }), bar(74, 26, 10, 34, { up: true, tone: 'red', on: 'loss', from: { v: 0.8 } }), text('loss', 74, 49, { size: 5, on: 'loss' })],
  'Backpropagation finds which weights are to blame.': [loop('backward', 42, 29, 62, { on: 'finds' }), model('glass', 84, 28, 22, { on: 'blame' })],
  'Then every weight is moved a little, and the next batch comes.': [...models([['knob', undefined, { go: [['moved', { r: 30 }]] }], ['knob', undefined, { go: [['moved', { r: -25 }]] }]], 20, 28, 24, 22), arrow(64, 28, 10, { tone: 'grey', on: 'next' }), model('cards', 84, 28, 22, { on: 'batch' })],
  // Before the long run
  'First let the model learn a handful of examples only.': [...models([['photo_cat', 'handful'], ['photo_dog', 'handful'], ['photo_cat', 'examples']], 14, 28, 17, 15), arrow(61, 28, 6, { tone: 'orange', on: 'learn' }), loop('machine', 83, 30, 28)],
  'The loss on them should soon be close to zero.': [loop('machine', 26, 30, 40), bar(58, 26, 10, 34, { up: true, tone: 'red', on: 'loss', from: { v: 0.9 }, go: [['zero', { v: 0.04 }]] }), text('loss', 58, 49, { size: 5, on: 'loss' }), model('check', 84, 28, 22, { on: 'zero' })],
  'If it is not, there is a mistake in the data or in the program.': [model('stop', 18, 28, 24, { on: 'not' }), model('spreadsheet', 50, 28, 30, { on: 'data' }), model('laptop', 82, 28, 30, { on: 'program' })],
  'This is a check of the program, not the real training.': [model('laptop', 26, 28, 36, { on: 'program' }), model('glass', 42, 38, 18, { on: 'check' }), loop('machine', 76, 30, 32, { on: 'real' }), model('cross', 76, 30, 18, { on: 'training' })],
  'Then try a few learning rates for a short time, and take one where the loss falls quickly and calmly.': [...chips([['0.001', 'rates', { tone: 'grey' }], ['0.01', 'rates', { tone: 'green' }], ['0.1', 'rates', { tone: 'grey' }]], 24, 14, 26, { size: 5.4 }), loop('valley', 38, 39, 36, { on: 'falls' }), model('check', 74, 40, 20, { on: 'calmly' })],
  // What to watch
  'After every epoch, look at two numbers, the loss on the training set and the loss on the validation set.': [model('eye', 16, 28, 22, { on: 'look' }), bar(46, 24, 11, 32, { id: 'a', up: true, tone: 'blue', on: 'training', from: { v: 0.6 } }), text('training', 46, 46, { size: 4.6, on: 'training' }), bar(76, 24, 11, 32, { id: 'b', up: true, tone: 'orange', on: 'validation', from: { v: 0.7 } }), text('validation', 76, 46, { id: 'vt', size: 4.6, on: 'validation' })],
  'Say the first goes from nine to five to three, and the second from nine to six to four.': [...pairs([[0.9, 0.9], [0.5, 0.6], [0.3, 0.4]], 'nine'), ...legend],
  'Small jumps are normal.': [...pairs([[0.6, 0.66], [0.45, 0.6], [0.5, 0.54], [0.36, 0.48]]), ...legend, model('calm', 95, 9, 9, { on: 'normal' })],
  'What counts is the direction over several epochs.': [...pairs([[0.85, 0.9], [0.62, 0.72], [0.5, 0.58], [0.34, 0.46]]), arrow(52, 14, 62, { turn: 14, tone: 'green', on: 'direction' }), ...legend],
  // What to correct
  'If both stay high, it underfits, or learns too little, so give it more units, better features or time.': [bar(12, 26, 7, 34, { id: 'a', up: true, tone: 'blue', on: 'high', from: { v: 0.9 } }), bar(21, 26, 7, 34, { id: 'b', up: true, tone: 'orange', on: 'high', from: { v: 0.92 } }), model('layers', 41, 28, 19, { on: 'units' }), model('ruler', 65, 28, 18, { on: 'features' }), model('clock', 88, 28, 18, { on: 'time' })],
  'If the training loss falls to one and the other stays at five, it learns by heart: overfitting.': [...pairs([[0.8, 0.85], [0.5, 0.6], [0.25, 0.5], [0.1, 0.5]], 'falls'), ...legend],
  'Then it needs more examples, or a smaller model.': [...models([['photo_cat', 'more'], ['photo_dog', 'examples'], ['photo_cat_grey', 'examples']], 14, 28, 15, 14), text('or', 58, 28, { size: 6, on: 'or' }), model('machine', 80, 30, 34, { on: 'model', go: [['model', { size: 20 }]] })],
  // When to stop
  'Stop when it has not improved for several epochs, and keep the weights of the best epoch, here the third, not of the last one.': [model('stop', 16, 28, 26), chip('best: epoch 3', 51, 17, { tone: 'green', size: 5.6, on: 'best' }), model('safe', 88, 17, 16, { on: 'keep' }), chip('last: epoch 5', 51, 41, { tone: 'grey', size: 5.6, on: 'last' }), model('cross', 87, 41, 15, { on: 'last' })],
  'This is called early stopping.': [model('stop', 34, 26, 32), model('clock', 68, 26, 28, { on: 'early' }), chip('early stopping', 50, 51, { tone: 'navy', size: 5.6, on: 'early', how: 'up' })],
  'After that point the model only learns its examples by heart.': [model('flag', 16, 28, 26), loop('machine', 50, 30, 32), arrow(30, 30, 6, { tone: 'grey', on: 'learns' }), model('book', 83, 28, 25, { on: 'heart' })],
  // The final test
  'Now nothing is changed any more, and you open the test set once.': [model('knob', 18, 28, 24), model('padlock', 18, 46, 14, { on: 'nothing' }), loop('unlocking', 54, 28, 36, { on: 'open' }), model('exam', 84, 28, 26, { on: 'test' })],
  'Compare its score with a simple baseline and with the validation score.': bars([['baseline', 0.5, 'baseline', 'grey'], ['validation', 0.86, 'validation', 'orange'], ['test', 0.83, undefined, 'purple']], 24, 26, 26, 34, 12),
  'If the test is much worse, say seventy instead of ninety, the settings were fitted to the validation set, or the parts are not alike.': [...bars([['valid. 90', 0.9, undefined, 'orange'], ['test 70', 0.7, 'worse', 'purple']], 14, 26, 23, 34, 10), model('knob', 62, 28, 18, { on: 'settings' }), model('apple', 80, 28, 12, { on: 'parts' }), model('strawberry', 93, 28, 11, { on: 'alike' })],
  'Look at single mistakes too.': [model('glass', 24, 28, 28), model('photo_cat', 58, 28, 22, { on: 'single' }), model('cross', 83, 28, 18, { on: 'mistakes' })],
  // Good enough, or another round
  'If the score is good enough, the model goes to work, and you keep watching it.': [model('check', 16, 28, 22, { on: 'good' }), loop('machine', 46, 30, 32), model('phone', 72, 28, 26, { on: 'work' }), model('eye', 90, 14, 15, { on: 'watching' })],
  'If not, the mistakes tell you what to improve, the data, the features or the model.': [model('cross', 14, 28, 20, { on: 'mistakes' }), model('spreadsheet', 39, 28, 21, { on: 'data' }), model('ruler', 64, 28, 18, { on: 'features' }), model('layers', 87, 28, 19, { on: 'model' })],
  'Then the round begins again.': [model('round_again', 50, 28, 42, { go: [['again', { r: 180 }]] })],
  'The next final score needs new test examples, because you have seen these.': [chip('new', 26, 12, { tone: 'green', size: 6, on: 'new' }), model('exam', 26, 34, 28, { on: 'examples' }), model('exam', 74, 34, 28, { id: 'old' }), model('eye', 74, 12, 18, { on: 'seen' }), model('cross', 74, 36, 16, { on: 'these' })],
  // Reading the gap
  'Two numbers tell you what is wrong.': [...chips([['0.20', 'two', { tone: 'blue' }], ['0.70', 'numbers', { tone: 'orange' }]], 26, 28, 28, { size: 8 }), model('question', 84, 28, 24, { on: 'wrong' })],
  'The training loss itself says how much the model has understood.': [bar(24, 26, 12, 34, { up: true, tone: 'blue', on: 'loss', from: { v: 0.2 } }), text('training', 24, 49, { size: 4.8 }), loop('machine', 58, 30, 34, { on: 'model' }), model('bulb', 86, 26, 22, { on: 'understood' })],
  'The gap between training and validation says how much it has only learned by heart.': [bar(20, 26, 12, 34, { id: 'a', up: true, tone: 'blue', on: 'training', from: { v: 0.2 } }), text('training', 20, 49, { size: 4.4, on: 'training' }), bar(48, 26, 12, 34, { id: 'b', up: true, tone: 'orange', on: 'validation', from: { v: 0.7 } }), text('validation', 48, 49, { id: 'vt', size: 4.4, on: 'validation' }), model('book', 82, 28, 28, { on: 'heart' })],
  'A high loss calls for a stronger model.': [bar(24, 26, 12, 36, { up: true, tone: 'red', on: 'loss', from: { v: 0.9 } }), arrow(46, 28, 10, { tone: 'grey', on: 'calls' }), model('layers', 76, 28, 34, { on: 'stronger' })],
  'A wide gap calls for more examples.': [bar(16, 26, 10, 34, { id: 'a', up: true, tone: 'blue', from: { v: 0.2 } }), bar(32, 26, 10, 34, { id: 'b', up: true, tone: 'orange', on: 'gap', from: { v: 0.8 } }), arrow(50, 28, 9, { tone: 'grey', on: 'calls' }), ...models([['photo_cat', 'more'], ['photo_dog', 'examples']], 70, 28, 18, 17)],
  // Lowering the rate
  'A large learning rate gets near the lowest point quickly, and then jumps to and fro around it.': [loop('leap', 42, 29, 58, { on: 'quickly' }), model('knob', 84, 28, 24)],
  'So many trainings lower the rate on the way, for example to a tenth each time the validation loss stands still.': [...chips([['0.1', 'rate', { tone: 'orange', size: 8 }], ['0.01', 'tenth', { tone: 'teal', size: 7 }], ['0.001', 'still', { tone: 'blue', size: 6 }]], 20, 28, 30)],
  'Large steps first and small steps later reach a lower loss.': [arrow(24, 16, 30, { id: 'a', turn: 25, tone: 'orange', on: 'large' }), arrow(52, 29, 17, { id: 'b', turn: 20, tone: 'teal', on: 'small' }), arrow(70, 36, 9, { id: 'c', turn: 15, tone: 'blue', on: 'later' }), model('flag', 86, 32, 24, { on: 'lower' })],
};
