// What is AI? One scene for each sentence, named by the sentence itself.
const { arrow, bar, chip, dot, grid, loop, model, panel, pico, text } = require('./kit');

const SEVEN = ['00000000', '01111110', '00000110', '00001100', '00011000', '00110000', '00110000', '00000000'];
// three dials in a row, each turned from its first place by so many degrees at a word
const dials = (y, size, word, turns, first = [0, 0, 0]) => turns.map((r, i) => model('knob', 28 + 22 * i, y, size, { id: `dial${i}`, from: { r: first[i] }, go: [[word, { r }]] }));
const HOME = [[24, 20, 'teal'], [31, 26, 'teal'], [22, 30, 'teal'], [50, 40, 'orange'], [58, 45, 'orange'], [48, 48, 'orange'], [74, 18, 'purple'], [80, 25, 'purple'], [71, 27, 'purple']];
const MIXED = [[50, 14], [20, 44], [64, 34], [30, 16], [78, 44], [38, 32], [26, 28], [56, 50], [44, 22]];

module.exports = {
  // What is AI?
  'Hello, I am Professor Pico.': [pico('wave', 50, 27, 46), chip('Professor Pico', 50, 54, { on: 'professor', how: 'up' })],
  'Most programs follow rules that a person wrote down.': [
    model('laptop', 74, 32, 34, { on: 'programs', how: 'right' }), model('rules', 48, 28, 28, { on: 'rules', from: { x: 28 }, go: [['wrote', { x: 48 }]] }),
    model('writer', 20, 32, 38, { on: 'person', how: 'left' }),
  ],
  "Much of today's AI is different.": [
    model('laptop', 74, 32, 34, { go: [['AI', { x: 24, s: 0.7, o: 0.45 }]] }), model('rules', 48, 28, 28, { go: [['AI', { x: 24, y: 14, s: 0.5, o: 0.45 }]] }),
    loop('machine', 73, 30, 44, { on: 'AI', how: 'right' }), text('≠', 43, 30, { size: 12, tone: 'orange', on: 'different' }),
  ],
  'Nobody writes the rules for its task.': [
    model('writer', 20, 32, 38, { go: [['nobody', { o: 0.35 }]] }), model('rules', 44, 28, 28, { go: [['task', { o: 0.35 }]] }), model('cross', 44, 28, 22, { on: 'rules' }),
    loop('machine', 76, 32, 38),
  ],
  'The program works them out, from examples or from trying things.': [
    loop('machine', 50, 34, 44), model('bulb', 50, 9, 15, { on: 'out', how: 'fade' }),
    model('photo_cat', 14, 20, 20, { on: 'examples', how: 'left' }), model('photo_dog', 14, 44, 20, { on: 'examples', how: 'left' }),
    model('gamepad', 86, 32, 23, { on: 'trying', how: 'right' }),
  ],
  // Learning from examples
  'Show a child many cats and many dogs, and soon they can tell a new cat from a new dog.': [
    model('child', 50, 34, 38), model('cat', 13, 18, 20, { on: 'cats', how: 'left' }), model('cat_grey', 28, 14, 18, { on: 'cats', how: 'left' }), model('cat', 14, 44, 18, { id: 'cat3', on: 'cats', how: 'left', off: 'soon' }),
    model('dog', 87, 18, 20, { on: 'dogs', how: 'right' }), model('dog', 72, 14, 18, { id: 'dog2', on: 'dogs', how: 'right' }), model('dog', 86, 44, 18, { id: 'dog3', on: 'dogs', how: 'right', off: 'soon' }),
    model('cat_black', 18, 40, 22, { on: 'cat', how: 'up' }), chip('cat', 18, 55, { tone: 'green', on: 'cat' }),
    model('dog_white', 82, 40, 22, { on: 'dog', how: 'up' }), chip('dog', 82, 55, { tone: 'green', on: 'dog' }),
  ],
  'A machine learns in a similar way.': [
    model('child', 20, 34, 34), loop('machine', 68, 34, 46, { on: 'machine', how: 'right' }), text('=', 41, 34, { size: 12, tone: 'orange', on: 'similar' }),
    model('photo_cat', 58, 10, 15, { on: 'learns', how: 'down' }), model('photo_dog', 76, 10, 15, { on: 'learns', how: 'down' }),
  ],
  'It needs enough good examples to find the pattern.': [
    ...['photo_cat', 'photo_dog', 'photo_cat_grey', 'photo_dog_white', 'photo_cat', 'photo_dog'].map((name, i) => model(name, 14 + 16 * (i % 3), 18 + 24 * Math.floor(i / 3), 19, { on: 0.12 + 0.07 * i, how: 'down' })),
    model('glass', 82, 22, 26, { on: 'find', from: { x: 30, y: 30 }, go: [['pattern', { x: 78, y: 18 }]] }), chip('pointed ears: cat', 77, 40, { tone: 'orange', on: 'pattern', how: 'up' }), chip('floppy ears: dog', 77, 51, { tone: 'blue', on: 0.93, how: 'up' }),
  ],
  // Everything becomes numbers
  'A machine can only work with numbers.': [
    loop('machine', 58, 32, 50), model('photo_cat', 15, 14, 20, { how: 'left', go: [['only', { o: 0.35 }]] }), model('cross', 15, 14, 13, { on: 'only' }),
    text('3  0  7', 14, 38, { size: 7, tone: 'orange', on: 'numbers', how: 'left' }), model('check', 14, 50, 11, { on: 0.95 }),
  ],
  'So a picture becomes a grid of numbers, one for each dot.': [
    grid(SEVEN, 25, 30, 40, { on: 'picture', how: 'left' }), arrow(50, 30, 9, { tone: 'orange', on: 'becomes', how: 'fade' }), grid(SEVEN, 75, 30, 40, { id: 'numbers', numbers: true, on: 'grid', how: 'right' }),
    panel(27.5, 17.5, 7, 7, { id: 'here', hollow: true, tone: 'orange', on: 'one' }), panel(77.5, 17.5, 7, 7, { id: 'there', hollow: true, tone: 'orange', on: 'each' }),
  ],
  'Sounds and words are turned into numbers too.': [
    model('speaker', 18, 18, 24, { on: 'sounds', how: 'left' }), chip('hello', 18, 46, { tone: 'purple', size: 7, on: 'words', how: 'left' }),
    arrow(42, 18, 14, { tone: 'orange', on: 'turned', how: 'fade' }), arrow(42, 46, 14, { tone: 'orange', on: 'turned', how: 'fade' }),
    text('0.2  0.7  0.4', 74, 18, { size: 6, on: 'numbers' }), text('8  5  12  12  15', 74, 46, { size: 6, on: 'numbers' }),
  ],
  // A model
  'A model is a machine with many small dials.': [loop('machine', 50, 28, 62), chip('a model', 50, 54, { on: 'model', how: 'up' }), model('glass', 47, 30, 26, { on: 'dials', from: { x: 47 }, how: 'right' })],
  'Numbers go in, the dials change them step by step, and an answer comes out.': [
    loop('machine', 50, 30, 50), text('3  0  7', 10, 30, { size: 7, tone: 'orange', how: 'left', go: [['in', { x: 26, s: 0.4, o: 0 }]] }),
    ...[1, 2, 3].map((n) => chip(`step ${n}`, 30 + 20 * (n - 1), 54, { tone: 'navy', on: n === 1 ? 'dials' : n === 2 ? 'step' : 'step#2', how: 'up' })),
    chip('cat', 87, 30, { tone: 'green', size: 7, on: 'answer', how: 'fade', from: { x: 72, s: 0.5 }, go: [['comes', { x: 87, s: 1 }]] }),
  ],
  'Different dial settings give different answers.': [
    ...dials(17, 16, 'settings', [120, -80, 50]), model('photo_cat', 14, 44, 20, { on: 0 }), arrow(38, 44, 18, { tone: 'orange' }),
    chip('dog', 66, 44, { tone: 'blue', size: 8, go: [['answers', { text: 'cat' }]] }),
  ],
  // Training
  'Training is how the dials get set.': [...dials(26, 21, 'set', [60, -45, 130], [-70, 40, 0]), pico('build', 87, 47, 22), chip('training', 50, 50, { on: 'training', how: 'up' })],
  'The model makes a guess.': [model('photo_cat', 14, 30, 24, { how: 'left' }), loop('machine', 50, 32, 42), chip('dog?', 86, 30, { id: 'guess', tone: 'blue', size: 7, on: 'guess', how: 'fade', from: { x: 72 }, go: [['guess', { x: 86 }]] })],
  'The guess is checked.': [
    model('photo_cat', 24, 28, 28), chip('dog?', 70, 28, { id: 'guess', tone: 'blue', size: 9 }), model('glass', 72, 30, 30, { on: 'guess', how: 'right', off: 0.9 }), model('cross', 88, 42, 16, { on: 'checked' }),
  ],
  'Each dial is turned a tiny bit to make the guess better.': [
    ...dials(18, 21, 'turned', [22, -18, 25]), model('photo_cat', 26, 46, 18), chip('dog?', 62, 46, { id: 'guess', tone: 'blue', size: 6, go: [['better', { text: 'dog? or cat?' }]] }),
  ],
  'Then it does that again, thousands of times.': [
    model('round_again', 50, 27, 42, { go: [['again', { r: 180 }], ['thousands', { r: 540 }], ['times', { r: 900 }]] }), text('1', 50, 27, { size: 9, id: 'count', go: [['again', { text: '2' }], ['thousands', { text: '100' }], ['of', { text: '1000' }], ['times', { text: '5000' }]] }),
    text('guess', 14, 27, { size: 5 }), text('check', 86, 16, { size: 5 }), text('turn', 86, 38, { size: 5 }), chip('cat!', 50, 54, { tone: 'green', on: 'times', how: 'up' }),
  ],
  // Mistakes are the teacher
  'How wrong a guess is, we call the error.': [
    model('target', 30, 30, 46), model('dart', 62, 18, 22, { on: 'wrong', from: { x: 100, y: -10 }, go: [['wrong', { x: 62, y: 18 }]], how: 'fade' }),
    arrow(43, 27, 20, { turn: 171, tone: 'orange', on: 'is', how: 'fade' }), chip('the error', 72, 44, { tone: 'red', size: 6, on: 'error' }),
  ],
  'A big error means a big change to the dials.': [
    text('error', 13, 8, { size: 5 }), bar(13, 33, 11, 40, { id: 'error', up: true, tone: 'red', on: 'error' }), arrow(32, 30, 12, { tone: 'orange', on: 'means', how: 'fade' }),
    model('knob', 66, 30, 40, { id: 'dial0', go: [['change', { r: 150 }]] }),
  ],
  'As training goes on, the error gets smaller.': [
    text('error', 13, 8, { size: 5 }), bar(13, 33, 11, 40, { id: 'error', up: true, tone: 'red' }),
    ...[['on', 0.72], ['error', 0.5], ['gets', 0.32], ['smaller', 0.15]].map(([word, v], i) => bar(30 + 15 * i, 33, 11, 40, { up: true, tone: 'red', on: word, from: { v } })),
    arrow(50, 57, 60, { tone: 'grey', on: 'training', how: 'left' }), model('gold_star', 90, 12, 14, { on: 0.95 }),
  ],
  'So every mistake tells the model how to improve.': [
    model('cross', 16, 28, 22, { on: 'mistake' }), arrow(34, 28, 10, { tone: 'orange', on: 'tells', how: 'fade' }), loop('machine', 62, 32, 44), model('bulb', 62, 9, 15, { on: 'how', how: 'fade' }), model('check', 91, 30, 15, { on: 'improve' }),
  ],
  // The real test
  'Answering questions you have already seen proves little.': [
    model('exam', 21, 27, 38, { id: 'old', on: 'already', how: 'left', from: { r: -8 } }), model('exam', 38, 28, 40, { on: 'questions' }), chip('seen before', 30, 53, { tone: 'grey', on: 'seen', how: 'up' }), pico('think', 74, 32, 38, { on: 0.05, how: 'right' }),
  ],
  'So a model is tested on examples it has never seen before.': [
    loop('machine', 28, 32, 42), model('photo_cat_grey', 74, 30, 32, { on: 'examples', how: 'fade' }), model('shades', 74, 28, 38, { id: 'curtain', on: 'tested', how: 'down', go: [['never', { y: -18 }]] }), chip('new!', 74, 53, { tone: 'orange', on: 'seen', how: 'up' }),
  ],
  'Doing well on those is what counts.': [
    model('photo_cat_grey', 20, 30, 28), chip('cat', 20, 52, { tone: 'green', on: 'well', how: 'up' }), model('check', 45, 30, 18, { on: 'well' }), model('gold_star', 74, 28, 34, { on: 'counts' }),
  ],
  // Three ways to learn
  'A model can learn from examples that come with answers.': [
    ...[['photo_cat', 'cat'], ['photo_dog', 'dog'], ['photo_cat_grey', 'cat']].flatMap(([name, answer], i) => [model(name, 18 + 22 * i, 24, 21, { on: 'examples', how: 'down' }), chip(answer, 18 + 22 * i, 43, { tone: 'green', on: 'answers', how: 'up' })]),
    loop('machine', 86, 28, 24), chip('1', 6, 7, { id: 'way', tone: 'navy' }),
  ],
  'It can learn by trying things and seeing what works, like learning a game.': [
    chip('2', 6, 7, { id: 'way', tone: 'navy' }), model('cross', 22, 20, 15, { on: 'trying' }), model('cross', 42, 20, 15, { id: 'cross2', on: 'things' }), model('check', 62, 20, 17, { on: 'works' }), model('gold_star', 82, 19, 18, { on: 0.55 }),
    model('gamepad', 50, 46, 30, { on: 'learning', how: 'up' }),
  ],
  'Or it can look for groups in examples that have no answers at all.': [
    chip('3', 6, 7, { id: 'way', tone: 'navy' }), ...HOME.map(([x, y, tone], i) => dot(MIXED[i][0], MIXED[i][1], 'grey', { id: `dot${i}`, size: 5, off: 'answers', go: [['groups', { x, y }]] })),
    ...HOME.map(([x, y, tone], i) => dot(x, y, tone, { id: `found${i}`, size: 5, on: 'answers', how: 'fade' })),
  ],
  // Where to go next
  'That is all you need to begin.': [pico('cap', 34, 30, 44), model('flag', 74, 32, 36, { on: 'begin', how: 'up' })],
  'Try the quiz to check yourself, then pick a lesson.': [model('cards', 27, 30, 38, { on: 'quiz', how: 'left' }), model('check', 27, 50, 14, { on: 'yourself' }), model('stairs', 74, 30, 36, { on: 'pick', how: 'right' })],
  'Each one starts by explaining its own ideas, and then lets you watch a model learn.': [
    pico('read', 20, 32, 36), model('bulb', 41, 18, 17, { on: 'ideas' }), loop('machine', 74, 20, 36, { on: 'watch', how: 'right' }),
    ...[0.25, 0.55, 0.95].map((v, i) => bar(64 + 10 * i, 46, 6, 18, { up: true, tone: 'green', on: i === 0 ? 'model' : 'learn', from: { v } })),
  ],
};
