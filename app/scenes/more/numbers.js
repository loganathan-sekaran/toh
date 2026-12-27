// Numbers you need: one scene for each sentence of the lesson and of its deeper ideas.
const { arrow, bars, chip, chips, formula, loop, model, models, text } = require('../kit');

module.exports = {
  'A model is judged by counting.': [loop('machine', 26, 30, 34), ...chips([['1', 'counting'], ['2', 'counting'], ['3', 'counting']], 58, 28, 14, { tone: 'navy', size: 6.5 })],
  'Out of one hundred pictures it got ninety right.': [...models([['photo_cat'], ['photo_dog'], ['photo_cat_grey']], 14, 22, 18, 18), ...bars([['right', 0.9, 'ninety', 'teal'], ['wrong', 0.1, 'ninety', 'orange']], 72, 22, 16, 30, 10)],
  'That share, ninety in a hundred, is called its accuracy.': [...formula([['90', 'ninety', 'teal'], ['in', 'ninety'], ['100', 'hundred', 'navy']], 22), chip('accuracy', 50, 44, { tone: 'purple', size: 5.6, on: 'accuracy', how: 'up' })],
  'Per cent means out of a hundred.': [chip('per cent', 28, 28, { tone: 'purple', size: 6 }), text('=', 50, 28, { size: 8, on: 'means' }), chip('out of 100', 74, 28, { tone: 'navy', size: 5.6, on: 'hundred' })],
  'Forty five right out of fifty is the same share as ninety out of a hundred, so both are ninety per cent.': [chip('45 of 50', 22, 20, { tone: 'teal', size: 5.4 }), chip('90 of 100', 22, 38, { tone: 'teal', size: 5.4, on: 'ninety' }), arrow(48, 28, 10, { tone: 'grey', on: 'both' }), chip('90 per cent', 76, 28, { tone: 'purple', size: 5.6, on: 'both' })],
  'Shares let you compare tests of different sizes.': [model('exam', 22, 30, 22), model('exam', 50, 28, 34, { id: 'big', on: 'different' }), model('scales', 82, 30, 26, { on: 'compare' })],
  'An average sums up many numbers in one.': [...chips([['2', 0], ['4', 0], ['6', 0]], 16, 28, 14, { tone: 'navy', size: 6.5 }), arrow(58, 28, 10, { tone: 'orange', on: 'one' }), chip('4', 80, 28, { tone: 'teal', size: 8, on: 'one' })],
  'Add them and divide by how many there are.': [...formula([['2 + 4 + 6', 'add', 'navy'], ['=', 'add'], ['12', 'add', 'navy']], 18, 6.4), ...formula([['12', 'divide', 'navy'], ['÷', 'divide'], ['3', 'many', 'orange']], 40, 6.4)],
  'The errors two, four and six have the average four.': [...bars([['2', 0.33, 'two', 'orange'], ['4', 0.66, 'four', 'orange'], ['6', 1, 'six', 'orange']], 22, 22, 16, 28, 9), chip('average 4', 80, 28, { tone: 'teal', size: 5.6, on: 'average' })],
  'A chance says how likely something is, from zero for never to one for always.': [chip('0', 14, 28, { tone: 'grey', size: 7, on: 'zero' }), text('never', 14, 44, { size: 4.2, on: 'never' }), arrow(50, 28, 44, { tone: 'navy', on: 'likely' }), chip('1', 86, 28, { tone: 'teal', size: 7, on: 'one' }), text('always', 86, 44, { size: 4.2, on: 'always' })],
  'A coin lands heads with a chance of one half.': [loop('toss', 30, 30, 36), chip('one half', 70, 28, { tone: 'purple', size: 6, on: 'half' })],
  'A model that says cat with a chance of nine tenths is fairly sure, and still wrong one time in ten.': [model('photo_cat', 18, 26, 26), ...bars([['cat', 0.9, 'nine', 'teal'], ['other', 0.1, 'nine', 'grey']], 46, 22, 15, 28, 9), model('cross', 84, 26, 18, { on: 'wrong' })],
  'A chart shows numbers as a picture.': [...chips([['9', 0], ['6', 0], ['3', 0]], 12, 28, 11, { tone: 'navy', size: 6 }), arrow(48, 28, 9, { tone: 'grey', on: 'picture' }), ...bars([['', 0.9, 'picture', 'teal'], ['', 0.6, 'picture', 'teal'], ['', 0.3, 'picture', 'teal']], 64, 22, 11, 28, 8)],
  'Along the bottom runs what you change, such as the days of training.': [...bars([['day 1', 0.9, 0, 'grey'], ['day 2', 0.6, 0, 'grey'], ['day 3', 0.3, 0, 'grey']], 30, 20, 20, 26, 10), arrow(50, 50, 60, { tone: 'orange', on: 'bottom' })],
  'Upwards runs what you measure, such as the error.': [...bars([['', 0.9, 0, 'grey'], ['', 0.6, 0, 'grey'], ['', 0.3, 0, 'grey']], 40, 24, 18, 30, 10), arrow(14, 26, 34, { tone: 'orange', turn: -90, on: 'upwards' }), text('error', 14, 50, { size: 4.4, on: 'error' })],
  'A line that falls means the error is shrinking.': [...bars([['', 0.95, 0, 'teal'], ['', 0.7, 'falls', 'teal'], ['', 0.45, 'falls', 'teal'], ['', 0.2, 'shrinking', 'teal']], 24, 22, 16, 30, 10), model('check', 86, 26, 18, { on: 'shrinking' })],
  'AI is full of big numbers.': [loop('machine', 28, 30, 34), chip('1,000,000,000', 68, 28, { tone: 'navy', size: 5, on: 'big' })],
  'A thousand thousands make a million, and a thousand millions make a billion.': [...bars([['thousand', 0.08, 0, 'grey'], ['million', 0.4, 'million', 'orange'], ['billion', 1, 'billion', 'teal']], 28, 22, 22, 30, 12)],
  'A large language model has billions of weights, more than there are people on earth.': [model('server', 26, 28, 34), chip('billions of weights', 26, 52, { tone: 'navy', on: 'billions', how: 'up' }), model('globe', 76, 28, 30, { on: 'people' })],
  // deeper
  'An average hides how far the numbers lie apart.': [chip('average 4', 28, 28, { tone: 'teal', size: 5.6 }), model('shades', 28, 14, 16, { on: 'hides' }), arrow(70, 28, 30, { tone: 'orange', on: 'apart' })],
  'The errors four, four and four, and the errors zero, two and ten, have the same average.': [...bars([['4', 0.4, 0, 'teal'], ['4', 0.4, 0, 'teal'], ['4', 0.4, 0, 'teal']], 12, 22, 10, 28, 7), ...bars([['0', 0.02, 'zero', 'orange'], ['2', 0.2, 'two', 'orange'], ['10', 1, 'ten', 'orange']], 62, 22, 10, 28, 7).map((a) => ({ ...a, id: a.id ? `u${a.id}` : undefined }))],
  'The second model is sometimes perfect and sometimes far off.': [loop('machine', 24, 30, 32), model('gold_star', 56, 22, 20, { on: 'perfect' }), model('cross', 82, 34, 22, { on: 'far' })],
  'Always look at the largest errors too, not only at the average.': [model('glass', 28, 28, 30), ...bars([['largest', 1, 'largest', 'orange'], ['average', 0.4, 'average', 'teal']], 62, 22, 20, 30, 11)],
  'Very large and very small numbers are written with powers of ten.': [...formula([['10', 0, 'navy'], ['to the power of', 'powers'], ['9', 'ten', 'orange']], 28, 6)],
  'A billion is ten to the power of nine.': [chip('1,000,000,000', 50, 18, { tone: 'navy', size: 5.4 }), ...formula([['10', 'ten', 'navy'], ['power', 'power'], ['9', 'nine', 'orange']], 40, 6.4)],
  'A learning rate of one thousandth is ten to the power of minus three.': [chip('0.001', 50, 18, { tone: 'navy', size: 6 }), ...formula([['10', 'ten', 'navy'], ['power', 'power'], ['-3', 'minus', 'orange']], 40, 6.4)],
  'To compare such numbers, compare their powers first.': [chip('9', 28, 28, { tone: 'orange', size: 8 }), model('scales', 52, 30, 28, { on: 'compare' }), chip('-3', 78, 28, { tone: 'orange', size: 8, on: 'powers' })],
};
