// Squeeze, letters, word meanings, mood and attention. One scene for each sentence.
const { arrow, bar, bars, chip, chips, dot, grid, line, loop, model, models, panel, pico, text } = require('./kit');

const SEVEN = ['00000000', '01111110', '00000110', '00001100', '00011000', '00110000', '00110000', '00000000'];
const BLUR = ['00000000', '01101110', '00000110', '00011100', '00011000', '00100000', '01110000', '00000000'];
const letters = (word, on = [], more = []) => [...word].map((l, i) => chip(l, 50 - 7 * (word.length - 1) + 14 * i, 24, { id: `l${i}`, tone: ['blue', 'orange', 'purple', 'teal', 'pink'][i % 5], size: 9, on: on[i], ...more[i] }));
// a bag of words or a row with weights
const sentence = (words, y, tones = {}, more = {}) => { let x = 50 - words.reduce((s, w) => s + w.length * 3 + 7, 0) / 2; return words.map((w, i) => { const wide = w.length * 3 + 7, at = x + wide / 2; x += wide; return chip(w, at, y, { id: `w${i}`, tone: tones[w] || 'grey', size: 5, ...more[w] }); }); };
const ann = (more) => ['Ann  3 apples', 'Ben  7 apples', 'Cem  5 apples'].map((w, i) => chip(w, 34, 13 + 16 * i, { id: `p${i}`, tone: 'grey', size: 5, ...(more && more[i]) }));

module.exports = {
  // ---- squeeze: Copying, the hard way
  'Here is a strange task.': [pico('think', 34, 30, 42), model('question', 74, 28, 30, { on: 'strange' })],
  'Look at a picture and draw it again.': [grid(SEVEN, 26, 28, 36), model('eye', 26, 53, 13, { on: 0 }), arrow(50, 28, 9, { tone: 'orange', on: 'draw', how: 'fade' }), grid(SEVEN, 76, 28, 36, { id: 'copy', on: 'again', how: 'fade' })],
  'That would be easy, except that everything has to pass through a tiny gap.': [grid(SEVEN, 14, 28, 24), panel(50, 12, 7, 24, { id: 'top', tone: 'navy', on: 'except' }), panel(50, 45, 7, 26, { id: 'low', tone: 'navy', on: 'except' }), arrow(34, 28, 12, { tone: 'orange', on: 'pass' }), arrow(66, 28, 12, { id: 'thru', tone: 'orange', on: 'gap' }), grid(SEVEN, 86, 28, 24, { id: 'copy', from: { o: 0.35 } })],
  'Only a few numbers fit through.': [grid(SEVEN, 14, 28, 24), panel(50, 12, 7, 24, { id: 'top', tone: 'navy' }), panel(50, 45, 7, 26, { id: 'low', tone: 'navy' }), text('3', 32, 28, { id: 'a', size: 7, tone: 'orange', on: 'few', go: [['fit', { x: 64 }]] }), text('7', 39, 28, { id: 'b', size: 7, tone: 'orange', on: 'numbers', go: [['through', { x: 72 }]] })],
  // Its own teacher
  'Nobody labels anything.': [grid(SEVEN, 32, 28, 36), chip('7', 72, 28, { tone: 'grey', size: 11 }), model('cross', 72, 28, 22, { on: 0.3 })],
  'The picture itself is the right answer.': [grid(SEVEN, 32, 28, 36), text('=', 55, 28, { size: 11, tone: 'orange', on: 'itself' }), model('check', 76, 28, 28, { on: 'answer' })],
  'Compare the copy with the original, and you know the error of every pixel.': [grid(SEVEN, 24, 28, 38, { on: 'original' }), grid(BLUR, 76, 28, 38, { id: 'copy' }), text('original', 24, 52, { size: 4, on: 'original' }), text('copy', 76, 52, { size: 4 }), ...[[71.3, 16], [71.3, 30], [71.3, 44]].slice(0, 2).map(([x, y], i) => panel([69, 71.3][i], [16.2, 25.8][i], 7, 7, { id: `e${i}`, hollow: true, tone: 'red', on: 'error' }))],
  'Learning like this, from the data alone, is called self supervised.': [grid(SEVEN, 30, 25, 32), model('round_again', 66, 25, 30, { on: 'learning', go: [['alone', { r: 180 }]] }), chip('self supervised', 50, 52, { tone: 'purple', size: 5.6, on: 'self', how: 'up' })],
  // Encoder and decoder
  'The first half squeezes and is called the encoder.': [grid(SEVEN, 12, 24, 20), loop('squeeze', 46, 24, 36), panel(37, 24, 19, 26, { hollow: true, tone: 'orange', on: 'first' }), chip('encoder', 36, 52, { tone: 'orange', on: 'encoder', how: 'up' })],
  'The second half rebuilds and is called the decoder.': [grid(SEVEN, 12, 24, 20), loop('squeeze', 46, 24, 36), chip('encoder', 36, 52, { tone: 'orange' }), panel(56, 24, 19, 26, { hollow: true, tone: 'teal', on: 'second' }), grid(SEVEN, 86, 24, 20, { id: 'copy', on: 'rebuilds', how: 'fade' }), chip('decoder', 62, 52, { tone: 'teal', on: 'decoder', how: 'up' })],
  'They are trained together, as one network, and invent their own secret code.': [loop('squeeze', 34, 26, 46), chip('one network', 34, 54, { tone: 'navy', on: 'network' }), model('padlock', 72, 20, 22, { on: 'secret' }), chip('3  7', 72, 44, { tone: 'orange', size: 7, on: 'code' })],
  // Keeping what matters
  'With so little room it cannot store pixels.': [grid(SEVEN, 24, 28, 36, { numbers: true, id: 'num' }), arrow(49, 28, 8, { tone: 'grey' }), panel(70, 28, 14, 14, { tone: 'navy' }), model('cross', 70, 28, 18, { on: 'cannot' }), text('64 numbers', 24, 52, { size: 4.2, on: 'pixels' })],
  'It has to find what the pictures have in common, such as round or straight, leaning or upright.': [...bars([['round', 0.3, 'round', 'orange'], ['straight', 0.8, 'straight', 'teal'], ['leaning', 0.6, 'leaning', 'purple'], ['upright', 0.4, 'upright', 'blue']], 36, 28, 18, 34, 10), model('glass', 13, 26, 22, { on: 'find' })],
  'The gap forces it to understand the pictures a little.': [loop('squeeze', 32, 28, 46), model('bulb', 76, 26, 34, { on: 'understand' })],
  // A map of pictures
  'With two numbers, every picture becomes a place on a map.': [model('world_map', 66, 30, 52), chip('3', 14, 20, { tone: 'orange', size: 7, on: 'two' }), chip('7', 14, 40, { id: 'n2', tone: 'orange', size: 7, on: 'numbers' }), grid(SEVEN, 30, 30, 14, { on: 'picture', go: [['place', { x: 72, y: 26 }]] })],
  'Nobody told the network which digit is which, and yet pictures of the same digit land close together.': [panel(50, 30, 88, 50, { tone: 'navy' }), ...[['7', 'orange', [[24, 16], [32, 22], [20, 27]]], ['0', 'teal', [[70, 14], [78, 21], [66, 24]]], ['1', 'purple', [[44, 42], [54, 45], [48, 36]]]].flatMap(([d, tone, places], j) => places.map(([x, y], i) => text(d, [30, 60, 45][i] + 6 * j, [30, 22, 40][i], { id: `m${j}${i}`, size: 7, tone, go: [['same', { x, y }]] })))],
  // Inventing pictures
  'Now throw away the first half.': [loop('squeeze', 44, 28, 44), panel(33, 28, 22, 30, { hollow: true, tone: 'red', on: 'first' }), model('trash', 14, 34, 24, { on: 'away' }), model('cross', 33, 28, 18, { on: 'half' })],
  'Pick any place on the map and let the second half draw it.': [model('world_map', 24, 28, 40), model('flag', 26, 22, 14, { on: 'place', how: 'down' }), arrow(52, 28, 9, { tone: 'orange', on: 'let', how: 'fade' }), model('funnel', 66, 28, 18, { on: 'second', from: { r: 90 } }), grid(SEVEN, 88, 28, 18, { on: 'draw', how: 'fade' })],
  'You get a digit that nobody ever wrote.': [grid(['00000000', '00111110', '00000110', '00001110', '00011100', '00011000', '00110000', '00000000'], 36, 28, 40, { on: 0 }), chip('new!', 74, 28, { tone: 'orange', size: 8, on: 'nobody' })],
  'Programs that make pictures build on this idea.': [model('laptop', 24, 30, 34, { on: 'programs' }), arrow(48, 28, 9, { tone: 'orange', on: 'make' }), model('photo_cat', 66, 22, 22, { on: 'pictures' }), model('photo_dog_white', 84, 34, 22, { on: 'pictures' })],
  // What it is good for
  'Autoencoders are used to clean up noisy pictures, and to sound an alarm.': [grid(BLUR, 16, 28, 24, { id: 'copy', on: 'noisy' }), arrow(33, 28, 7, { tone: 'orange', on: 'pictures' }), grid(SEVEN, 50, 28, 24, { on: 'pictures' }), loop('bell', 82, 28, 32, { on: 'alarm' })],
  'Something it has never met, like a cracked part in a factory, is rebuilt badly.': [model('gear_cracked', 26, 28, 36, { on: 'something' }), arrow(50, 28, 9, { tone: 'orange', on: 'rebuilt' }), model('gear', 74, 28, 36, { on: 'badly', from: { r: 20, o: 0.5 } })],
  'A bad copy is a warning.': [model('gear', 22, 28, 30, { from: { r: 20, o: 0.5 } }), text('≠', 42, 28, { size: 10, tone: 'red', on: 'copy' }), model('gear_cracked', 60, 28, 28), loop('bell', 86, 28, 26, { on: 'warning' })],

  // ---- letters: What comes next?
  'Cover the end of a word.': [...letters('tiger'), model('shades', 78, 25, 17, { on: 'cover', how: 'down' })],
  'After t, i, g, e, you expect an r.': letters('tiger', ['t', 'i', 'g', 'e', 'r']),
  'You learned that by reading.': [pico('read', 30, 30, 44), model('library', 74, 28, 40, { on: 'reading', how: 'right' })],
  'A machine can learn it in the same way, by guessing the next letter again and again.': [...letters('tige', [], []).map((a, i) => ({ ...a, x: 14 + 13 * i, y: 16 })), chip('r?', 70, 16, { tone: 'orange', size: 9, on: 'guessing' }), loop('machine', 34, 43, 28, { on: 'machine' }), model('round_again', 74, 43, 22, { on: 'again', go: [['again#2', { r: 180 }]] })],
  // Text is its own teacher
  'Nobody has to write down the right answers.': [model('writer', 30, 30, 36), model('exam', 66, 28, 32), model('cross', 66, 28, 22, { on: 'write' })],
  'The next letter is already there in the word.': [...letters('tiger'), arrow(64, 42, 16, { turn: -40, tone: 'orange', on: 'next' }), panel(78, 24, 14, 18, { hollow: true, tone: 'green', on: 'there' })],
  'Every bit of text ever written can be used for practice.': [model('library', 24, 28, 38, { on: 'text' }), model('envelope', 54, 18, 24, { on: 'ever' }), model('phone', 78, 28, 40, { on: 'written' }), model('notebook', 54, 42, 20, { on: 'used' })],
  'The big language models are trained in this way too.': [model('library', 20, 28, 34), arrow(43, 28, 9, { tone: 'orange', on: 'trained' }), model('server', 62, 28, 38, { on: 'big' }), model('phone', 86, 28, 34, { on: 'too' })],
  // A memory that is carried along
  'To guess well, you must remember what came before.': [...letters('tige').map((a) => ({ ...a, x: a.x - 14 })), chip('?', 78, 24, { tone: 'grey', size: 9 }), arrow(44, 44, 52, { turn: 180, tone: 'orange', on: 'remember', how: 'right' })],
  'A recurrent network reads one letter, updates a small memory, and passes it on to the next letter.': [loop('relay', 50, 27, 86), text('memory', 50, 55, { size: 5, on: 'memory' })],
  'The same weights are used at every step.': [...['t', 'i', 'g'].flatMap((l, i) => [chip(l, 20 + 30 * i, 45, { id: `l${i}`, tone: ['blue', 'orange', 'purple'][i], size: 7 }), dot(20 + 30 * i, 20, 'teal', { id: `u${i}`, size: 13 }), model('knob', 20 + 30 * i, 20, 11, { id: `k${i}`, on: ['same', 'used', 'step'][i], go: [['step', { r: 40 }]] })])],
  // Why counting is not enough
  'You could simply count which letter follows which.': [chip('t', 20, 28, { tone: 'blue', size: 9 }), arrow(36, 28, 9, { tone: 'grey' }), ...bars([['h', 0.9, 'count'], ['o', 0.5, 'letter'], ['i', 0.4, 'follows']], 56, 26, 15, 32, 10)],
  'But after an e almost anything can follow.': [chip('e', 14, 28, { tone: 'orange', size: 9, on: 'e' }), arrow(28, 28, 8, { tone: 'grey' }), ...bars(['r', 's', 'd', 'n', 'a', 't'].map((l) => [l, 0.35, 'anything', 'grey']), 42, 26, 10.5, 32, 7)],
  'Only with the whole beginning of the word in mind does the next letter become clear.': [...letters('tige').map((a, i) => ({ ...a, x: 12 + 12 * i, on: 'whole' })), arrow(60, 24, 8, { tone: 'orange', on: 'next' }), chip('r', 78, 24, { tone: 'green', size: 12, on: 'letter' }), model('check', 78, 46, 14, { on: 'clear' })],
  // Making things up
  'Let it guess the first letter, take that guess as given, and let it guess the next one.': [chip('m', 22, 24, { id: 'l0', tone: 'blue', size: 10, on: 'first' }), model('padlock', 22, 46, 12, { on: 'given' }), arrow(37, 24, 8, { tone: 'grey', on: 'let#2' }), chip('i', 52, 24, { id: 'l1', tone: 'orange', size: 10, on: 'next' })],
  'Go on until it guesses the end.': letters('mirel', [undefined, undefined, 'on', 'until', 'end']),
  'The result is a new word that sounds right but may never have existed.': [...letters('mirel'), model('speaker', 26, 47, 16, { on: 'sounds' }), chip('not in any book', 64, 48, { tone: 'orange', on: 'never' })],
  // Learning the rule or the list
  'With words that share a pattern, it learns the pattern.': [...['king', 'ring', 'sing'].map((w, i) => chip(w, 26, 12 + 17 * i, { tone: 'blue', size: 6.5, on: i ? 'share' : 0 })), arrow(50, 29, 9, { tone: 'orange', on: 'learns' }), chip('_ing', 76, 24, { tone: 'green', size: 10, on: 'pattern#2' }), model('bulb', 76, 47, 14, { on: 'pattern#2' })],
  'With a short list of unrelated names, there is no pattern to find, and it learns the list by heart.': [...['Zoe', 'Ali', 'Finn'].map((w, i) => chip(w, 22, 12 + 17 * i, { tone: ['purple', 'pink', 'teal'][i], size: 6.5, on: ['short', 'list', 'names'][i] })), model('glass', 48, 28, 22, { on: 'find' }), model('shelf', 78, 28, 36, { on: 'heart' })],
  'The data decides what can be learned.': [model('notebook', 20, 28, 30, { on: 'data' }), arrow(42, 20, 14, { turn: -25, tone: 'orange', on: 'decides' }), arrow(42, 38, 14, { id: 'a2', turn: 25, tone: 'orange', on: 'decides' }), model('bulb', 70, 14, 24, { on: 'learned' }), model('shelf', 70, 44, 24, { on: 'learned' })],

  // ---- meanings: Words are not numbers
  'A network can only calculate with numbers.': [loop('forward', 30, 28, 44), model('calculator', 74, 28, 36, { on: 'calculate' })],
  'You could number the words in a dictionary, but then cat might be five hundred and catalogue five hundred and one.': [model('book', 16, 28, 30, { on: 'dictionary' }), chip('cat', 46, 17, { tone: 'orange', size: 6, on: 'cat' }), text('500', 80, 17, { size: 8, on: 'five' }), chip('catalogue', 46, 39, { tone: 'blue', size: 6, on: 'catalogue' }), text('501', 80, 39, { size: 8, on: 'five#2' })],
  'Those numbers say nothing about meaning.': [model('cat', 24, 26, 30), text('500 ≈ 501', 52, 28, { size: 5.5 }), model('book', 80, 26, 30), model('cross', 52, 46, 15, { on: 'nothing' })],
  // A word and its company
  'You can tell a word by the company it keeps.': [chip('?', 50, 28, { tone: 'orange', size: 10, on: 'word' }), ...[['straw', 20, 14], ['hay', 80, 14], ['stable', 20, 44], ['ride', 80, 44]].map(([w, x, y], i) => chip(w, x, y, { tone: 'teal', on: i < 2 ? 'company' : 'keeps' }))],
  'The something sleeps on straw.': [model('hay', 50, 42, 46, { on: 'straw', how: 'up' }), chip('something', 50, 18, { id: 'some', tone: 'orange', size: 7, on: 'something' }), text('z z', 78, 12, { size: 7, on: 'sleeps' })],
  'Feed the something some hay.': [chip('something', 32, 28, { id: 'some', tone: 'orange', size: 7 }), model('hay', 90, 32, 26, { go: [['some', { x: 72 }]] })],
  'You have a good idea what something is, though nobody told you.': [chip('something', 30, 28, { id: 'some', tone: 'orange', size: 7, off: 0.6 }), model('horse', 30, 30, 40, { on: 0.6 }), model('bulb', 72, 24, 30, { on: 'idea' })],
  // A place for every word
  'Give each word a place on a map.': [model('world_map', 50, 30, 62), chip('cat', 30, 18, { tone: 'orange', on: 'word', how: 'down' }), chip('bus', 58, 40, { tone: 'blue', on: 'place', how: 'down' }), chip('dog', 76, 20, { tone: 'orange', on: 'map', how: 'down' })],
  'When a word turns up near certain others, move it a little towards the places that fit those others.': [panel(50, 30, 90, 52, { tone: 'navy' }), chip('cat', 24, 18, { tone: 'orange' }), chip('pet', 30, 34, { tone: 'orange', on: 'others' }), chip('bus', 74, 42, { tone: 'blue' }), chip('dog', 72, 18, { tone: 'orange', go: [['move', { x: 58, y: 20 }], ['fit', { x: 46, y: 24 }]] })],
  'After many sentences, words with the same company stand together.': [panel(50, 30, 90, 52, { tone: 'navy' }), chip('cat', 24, 18, { tone: 'orange' }), chip('pet', 30, 34, { tone: 'orange' }), chip('dog', 46, 24, { tone: 'orange' }), chip('bus', 74, 42, { tone: 'blue' }), chip('car', 82, 14, { tone: 'blue', on: 'many', go: [['same', { x: 80, y: 30 }]] }), panel(33, 26, 38, 32, { hollow: true, tone: 'orange', on: 'together' }), panel(77, 36, 22, 26, { hollow: true, tone: 'blue', on: 'together' })],
  // Embeddings
  'The list of numbers that stands for a word is called its embedding.': [chip('dog', 20, 24, { tone: 'orange', size: 8 }), arrow(40, 24, 9, { tone: 'grey' }), text('0.8  0.1  0.6', 72, 24, { size: 6, on: 'numbers' }), chip('embedding', 72, 44, { tone: 'purple', size: 6, on: 'embedding', how: 'up' })],
  'Words with similar meanings get similar numbers.': [chip('dog', 18, 18, { tone: 'orange', size: 7 }), text('0.8  0.1  0.6', 64, 18, { id: 'd', size: 6 }), chip('cat', 18, 40, { tone: 'orange', size: 7, on: 'similar' }), text('0.7  0.2  0.6', 64, 40, { id: 'c', size: 6, on: 'similar#2' }), model('check', 92, 29, 13, { on: 'numbers' })],
  'So a program can now work out that dog is closer to cat than to bus.': [model('dog', 40, 30, 28, { on: 'dog' }), model('cat', 16, 30, 28, { on: 'cat' }), model('bus', 86, 32, 26, { on: 'bus' }), line(28, 53, 22, { tone: 'green', on: 'cat', how: 'fade' }), line(64, 53, 44, { id: 'long', tone: 'red', on: 'bus', how: 'fade' })],
  // Direction matters
  'To compare two words, look at the direction in which they lie from the middle.': [model('compass', 26, 28, 38), dot(62, 40, 'navy', { size: 4, on: 'words' }), arrow(72, 31, 27, { turn: -45, tone: 'orange', on: 'direction' }), arrow(77, 38, 28, { id: 'a2', turn: -8, tone: 'blue', on: 'lie' })],
  'Same direction means alike.': [dot(30, 46, 'navy', { size: 4 }), arrow(46, 32, 38, { id: 'a1', turn: -44, tone: 'orange' }), arrow(49, 34, 44, { id: 'a2', turn: -33, tone: 'orange', on: 'same' }), chip('dog', 66, 14, { tone: 'orange' }), chip('cat', 77, 24, { tone: 'orange', on: 'same' }), model('check', 88, 44, 14, { on: 'alike' })],
  'Opposite directions mean very different.': [dot(50, 30, 'navy', { size: 4 }), arrow(66, 22, 28, { id: 'a1', turn: -27, tone: 'orange' }), arrow(34, 38, 28, { id: 'a2', turn: 153, tone: 'blue', on: 'opposite' }), chip('dog', 86, 14, { tone: 'orange' }), chip('bus', 13, 49, { tone: 'blue', on: 'directions' })],
  'How far out a word lies matters less.': [dot(20, 46, 'navy', { size: 4 }), arrow(33, 37, 26, { id: 'a1', turn: -33, tone: 'orange' }), arrow(51, 26, 70, { id: 'a2', turn: -33, tone: 'teal', on: 'far', from: { o: 0.5 } }), chip('dog', 52, 38, { tone: 'orange' }), chip('puppy', 86, 14, { tone: 'teal', on: 'out' }), text('=', 74, 44, { size: 10, on: 'less' })],
  // It learns our habits too
  'It learns from what people write, and that includes their prejudices.': [model('writer', 16, 32, 30), model('notebook', 40, 28, 24, { on: 'write' }), arrow(57, 28, 8, { tone: 'orange', on: 'learns' }), loop('machine', 80, 30, 32), chip('prejudice', 44, 52, { tone: 'red', on: 'prejudices' })],
  'If texts always say he for doctors and she for nurses, the numbers will say so too.': [model('doctor', 24, 26, 34, { on: 'doctors' }), chip('he', 24, 51, { tone: 'red', size: 6, on: 'doctors' }), model('nurse', 76, 26, 34, { on: 'nurses' }), chip('she', 76, 51, { tone: 'red', size: 6, on: 'nurses' }), text('0.9', 50, 28, { size: 9, on: 'numbers' })],
  'People have to check for that.': [text('he = doctor ?', 26, 28, { size: 5 }), model('writer', 80, 32, 34, { on: 'people', how: 'right' }), model('glass', 56, 26, 26, { on: 'check' })],

  // ---- mood: What a sentence feels like
  'Shops want to know if a review is friendly or angry.': [model('shop', 22, 28, 34), model('envelope', 52, 28, 22, { on: 'review' }), model('happy', 80, 16, 22, { on: 'friendly' }), model('angry', 80, 43, 22, { on: 'angry' })],
  'Nobody can read a million of them.': [...Array.from({ length: 12 }, (_, i) => model('envelope', 12 + 13 * (i % 4) + 5 * Math.floor(i / 4), 14 + 14 * Math.floor(i / 4), 14, { id: `e${i}`, on: 0.1 + 0.05 * i, how: 'down' })), pico('oops', 82, 32, 34, { on: 'million' })],
  'A program that sorts texts by mood does what is called sentiment analysis.': [model('envelope', 14, 24, 18), loop('machine', 42, 24, 30, { on: 'program' }), model('happy', 76, 13, 18, { on: 'mood' }), model('sad', 76, 35, 18, { on: 'mood' }), chip('sentiment analysis', 46, 53, { tone: 'purple', on: 'sentiment', how: 'up' })],
  // A bag of words
  'The simplest way is to forget the order.': [...sentence(['the', 'food', 'was', 'great'], 20, {}, { the: { go: [['forget', { x: 62, y: 42 }]] }, food: { go: [['forget', { x: 24, y: 40 }]] }, was: { go: [['order', { x: 78, y: 18 }]] }, great: { go: [['order', { x: 40, y: 14 }]] } })],
  'Shake all the words of a sentence in a bag, and look only at which ones are there.': [loop('shaking', 36, 29, 58), model('eye', 82, 12, 18, { on: 'look' }), ...['food', 'great', 'the', 'was'].map((w, i) => chip(w, 74 + 16 * (i % 2), 30 + 14 * Math.floor(i / 2), { id: `in${i}`, tone: 'grey', size: 4.4, on: 'which' }))],
  'That is crude, and works surprisingly often.': [model('bag', 30, 30, 38), model('check', 68, 28, 28, { on: 'works' })],
  // A weight for every word
  'Each word gets a weight.': [loop('weighing', 60, 29, 60), chip('great +1', 18, 18, { tone: 'green', size: 4.6, on: 'word' }), chip('awful −2', 18, 38, { tone: 'red', size: 4.6, on: 'weight' })],
  'Great pulls towards happy, awful pulls towards sad, and words like the pull nowhere.': [model('sad', 10, 28, 17), model('happy', 90, 28, 17), chip('great', 50, 12, { tone: 'green', size: 5, go: [['pulls', { x: 72 }]] }), chip('awful', 50, 28, { tone: 'red', size: 5, on: 'awful', go: [['pulls#2', { x: 28 }]] }), chip('the', 50, 44, { tone: 'grey', size: 5, on: 'the' })],
  'Add them all up.': [text('0', 14, 24, { size: 6 }), text('+', 26, 24, { on: 'add' }), text('2.1', 38, 24, { size: 7, tone: 'green', on: 'add' }), text('+', 50, 24, { id: 'p2', on: 'them' }), text('0.1', 62, 24, { size: 6, on: 'all' }), text('=', 73, 24, { on: 'up' }), chip('2.2', 87, 24, { tone: 'green', size: 6.5, on: 'up' }), model('happy', 87, 45, 15, { on: 'up' })],
  'The model finds these weights by itself, from sentences marked happy or sad.': [model('envelope', 14, 16, 17), model('happy', 31, 16, 13, { on: 'happy' }), model('envelope', 14, 42, 17, { id: 'e2' }), model('sad', 31, 42, 13, { on: 'sad' }), loop('machine', 62, 30, 34), model('knob', 88, 30, 17, { on: 'weights', go: [['itself', { r: 70 }]] })],
  // The trouble with not
  'The film was not good.': sentence(['The', 'film', 'was', 'not', 'good'], 28, { not: 'red', good: 'green' }, { not: { on: 'not' }, good: { on: 'good' } }),
  'A bag of words sees good, and smiles.': [model('bag', 24, 32, 36), chip('good', 52, 28, { tone: 'green', size: 6.5, on: 'good', from: { x: 52 } }), model('happy', 82, 28, 28, { on: 'smiles' })],
  'The little word not has to turn the meaning round, but a weight can only add or take away.': [chip('not', 12, 28, { tone: 'red', size: 7, on: 'not' }), model('happy', 36, 28, 26, { go: [['turn', { r: 180 }]] }), loop('weighing', 78, 29, 40, { on: 'weight' }), text('+   −', 78, 6, { size: 7, on: 'add' })],
  'It cannot turn other words around.': [chip('not', 20, 28, { tone: 'red', size: 7 }), model('round_again', 50, 28, 28), model('cross', 50, 28, 22, { on: 'cannot' }), chip('good', 82, 28, { tone: 'green', size: 7 })],
  // Looking at pairs
  'Let it also weigh two words together.': [loop('weighing', 68, 29, 58), chip('not', 11, 28, { tone: 'red', size: 5.4 }), chip('good', 35, 28, { tone: 'green', size: 5.4, go: [['together', { x: 26 }]] })],
  'Now not good can have a weight of its own, quite different from good.': [chip('not good', 28, 17, { tone: 'red', size: 6, on: 'not' }), text('−2', 62, 17, { size: 8, tone: 'red', on: 'weight' }), model('sad', 86, 17, 18, { on: 'own' }), chip('good', 28, 42, { tone: 'green', size: 6, on: 'different' }), text('+2', 62, 42, { size: 8, tone: 'green', on: 'good#2' }), model('happy', 86, 42, 18, { on: 'good#2' })],
  'But it must have met that very pair before, and there are very many pairs.': ['not good', 'not bad', 'not great', 'never dull', 'so good', 'too long', 'not nice', 'no fun', 'very bad'].map((w, i) => chip(w, 18 + 32 * (i % 3), 12 + 17 * Math.floor(i / 3), { tone: i ? 'grey' : 'green', size: 4.6, on: i ? 0.5 + 0.05 * i : 'pair' })),
  // It knows only what it was shown
  'Train it without a single not, and it scores full marks on sentences of that sort.': [chip('not', 22, 20, { tone: 'red', size: 6 }), model('cross', 38, 20, 12, { on: 'without' }), bar(60, 27, 13, 38, { up: true, tone: 'green', on: 'scores' }), text('100%', 60, 52, { size: 5, on: 'full' }), model('gold_star', 84, 26, 22, { on: 'marks' })],
  'Then show it one with not, and it fails.': [...sentence(['not', 'good'], 28, { not: 'red', good: 'green' }).map((a) => ({ ...a, x: a.x - 26 })), bar(66, 27, 13, 38, { up: true, tone: 'red', on: 'fails', from: { v: 0.1 } }), model('cross', 86, 27, 18, { on: 'fails' })],
  'A perfect score only holds for things like those in the test.': [model('exam', 24, 28, 36), model('gold_star', 24, 52, 11, { on: 'perfect' }), arrow(48, 28, 9, { tone: 'grey', on: 'only' }), model('exam', 72, 28, 36, { id: 'ex2', on: 'like' }), model('check', 90, 46, 13, { on: 'test' })],

  // ---- attention: You do not read every word equally
  'Ann has three apples, Ben has seven, Cem has five.': [...ann([{}, { on: 'Ben' }, { on: 'Cem' }]), model('apple', 76, 28, 32, { on: 'apples' })],
  'How many has Ben?': [...ann(), chip('Ben?', 78, 28, { tone: 'orange', size: 8, on: 'Ben' })],
  'Your eyes jump back to Ben, and ignore the rest.': [...ann([{ go: [['ignore', { o: 0.25 }]] }, {}, { go: [['ignore', { o: 0.25 }]] }]), model('eye', 80, 45, 22, { go: [['jump', { y: 29, x: 74 }]] }), panel(34, 29, 48, 13, { hollow: true, tone: 'orange', on: 'Ben' })],
  'Choosing what to look at is called attention.': [...ann([{ from: { o: 0.25 } }, {}, { from: { o: 0.25 } }]), model('eye', 74, 29, 22), panel(34, 29, 48, 13, { hollow: true, tone: 'orange' }), chip('attention', 76, 51, { tone: 'purple', size: 6, on: 'attention', how: 'up' })],
  // Queries and keys
  'Each question gets a query, a few numbers that say what it is looking for.': [model('question', 18, 26, 28), model('padlock', 46, 26, 26, { on: 'query' }), chip('query', 46, 50, { tone: 'orange', on: 'query' }), text('0.9  0.1', 78, 26, { size: 7, on: 'numbers' })],
  'Each item gets a key, a few numbers that say what it has to offer.': [...['Ann', 'Ben', 'Cem'].flatMap((n, i) => [chip(n, 18, 12 + 17 * i, { tone: 'grey', size: 5.4 }), model('key', 46, 12 + 17 * i, 20, { id: `k${i}`, on: 'key' }), text(['0.1  0.7', '0.9  0.2', '0.3  0.5'][i], 78, 12 + 17 * i, { size: 6, on: 'numbers' })])],
  'Where query and key fit well, that is where to look.': [loop('unlocking', 50, 24, 66), chip('question', 24, 48, { tone: 'orange', on: 'query' }), chip('Ben', 70, 50, { tone: 'green', size: 6, on: 'well' }), model('eye', 90, 14, 15, { on: 'look' })],
  // Shares that add up to one
  'The fits are turned into shares that add up to a hundred percent.': [model('pie', 26, 28, 36, { on: 'shares' }), ...bars([['Ann', 0.08, 'add'], ['Ben', 0.85, 'up', 'orange'], ['Cem', 0.07, 'hundred']], 58, 26, 15, 34, 10)],
  'More attention here means less over there.': [bar(30, 27, 15, 40, { id: 'here', up: true, tone: 'orange', from: { v: 0.4 }, go: [['more', { v: 0.85 }]] }), bar(70, 27, 15, 40, { id: 'over', up: true, tone: 'teal', from: { v: 0.6 }, go: [['less', { v: 0.15 }]] }), text('here', 30, 52), text('there', 70, 52)],
  'The answer is then a mixture of all items, each counted by its share.': [...['3 × 8%', '7 × 85%', '5 × 7%'].map((w, i) => chip(w, 24, 12 + 17 * i, { tone: i === 1 ? 'orange' : 'grey', size: 5, on: 'mixture' })), model('funnel', 57, 28, 24, { on: 'items' }), chip('about 7', 84, 28, { tone: 'green', size: 6.5, on: 'share' })],
  // Learning where to look
  'Nobody tells it where to look.': [loop('attention', 34, 30, 48), pico('point', 82, 32, 30), model('cross', 82, 30, 20, { on: 'nobody' })],
  'It is only told the right answer.': [loop('attention', 34, 30, 48), chip('7', 80, 28, { tone: 'green', size: 13, on: 'answer' })],
  'If it looked in the wrong place, the answer was wrong, and the blame flows back to the queries and keys.': [model('eye', 14, 16, 18), chip('5', 84, 28, { tone: 'red', size: 9, on: 'answer' }), model('cross', 84, 46, 13, { on: 'wrong#2' }), arrow(62, 28, 24, { turn: 180, tone: 'red', on: 'flows', how: 'right' }), model('padlock', 30, 38, 17, { on: 'queries' }), model('key', 40, 18, 17, { on: 'keys' })],
  'Next time they fit a little better.': [model('padlock', 62, 28, 34), model('key', 22, 28, 26, { go: [['fit', { x: 36 }], ['better', { x: 42 }]] }), model('check', 88, 28, 18, { on: 'better' })],
  // Near or far does not matter
  'A recurrent network reads word by word, and early words fade.': ['Once', 'a', 'red', 'fox', 'ran', 'home'].map((w, i) => chip(w, 9 + 16.4 * i, 28, { id: `f${i}`, tone: 'teal', size: 4.8, on: 0.14 + 0.07 * i, go: [['fade', { o: 0.15 + 0.17 * i }]] })),
  'Attention can look at any word directly, however long ago it was.': [...['Once', 'a', 'red', 'fox', 'ran', 'home'].map((w, i) => chip(w, 9 + 16.4 * i, 34, { id: `f${i}`, tone: 'teal', size: 4.8 })), model('eye', 90, 12, 16, { on: 'look' }), arrow(47, 18, 72, { turn: 173, tone: 'orange', on: 'directly', how: 'right' }), panel(9, 34, 17, 13, { hollow: true, tone: 'orange', on: 'ago' })],
  'That is why it works so well for long texts.': [model('library', 28, 28, 40, { on: 'long' }), model('eye', 60, 24, 22), model('check', 84, 28, 24, { on: 'well' })],
  // Transformers
  'Stack many layers of attention on top of each other, with small dense networks in between, and you have a transformer.': [loop('attention', 18, 28, 30, { on: 'attention' }), loop('forward', 82, 28, 28, { on: 'dense' }), model('layers', 50, 26, 34, { on: 'layers', how: 'down' }), chip('transformer', 50, 53, { tone: 'purple', size: 5.6, on: 'transformer', how: 'up' })],
  'The large language models behind chatbots are transformers with billions of weights.': [model('phone', 18, 28, 40, { on: 'language' }), model('layers', 50, 26, 32, { on: 'transformers' }), ...Array.from({ length: 9 }, (_, i) => model('knob', 74 + 9 * (i % 3), 16 + 10 * Math.floor(i / 3), 8, { id: `k${i}`, on: 'billions' })), text('billions', 83, 50, { on: 'weights' })],
};
