// The worked examples in the lessons: a measure is named together with numbers, and the numbers are right.
const test = require('node:test');
const assert = require('node:assert');
const { CONCEPTS } = require('../concepts');
const { SCENES } = require('../scenes');
const EXAMPLES = require('../scenes/examples');
const { Maze } = require('../core/maze');
const LESSONS = require('../lessons');

const say = (lesson, term) => CONCEPTS[lesson].find((idea) => idea.term === term).say;
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} is not ${b}`);
const percent = (v) => Math.round(v * 100);

// [lesson, idea, the words with the numbers, what has to be true about them]
const SUMS = [
  ['basics', 'A model', 'three becomes six. Turn the dial to four, and three becomes twelve', () => { near(3 * 2, 6); near(3 * 4, 12); }],
  ['basics', 'Mistakes are the teacher', 'the guess is seven and the right answer is ten, the error is three', () => near(10 - 7, 3)],
  ['data', 'Training, validation, test', 'Of a thousand examples, perhaps seven hundred', () => near(700 + 150 + 150, 1000)],
  ['cleaning', 'Missing values', 'ten, twenty and thirty, that is twenty', () => near((10 + 20 + 30) / 3, 20)],
  ['cleaning', 'One form for everything', 'two metres is about six and a half feet', () => assert.ok(Math.abs(2 / 0.3048 - 6.5) < 0.1)],
  ['line', 'One neuron', 'two hundred thousand plus fifty thousand, so two hundred and fifty thousand', () => near(100 * 2 + 50, 250)],
  ['line', 'The learning rate', 'leap over ten to eighteen, and from there back to minus one, further away each time', () => assert.ok(Math.abs(4 - 10) < Math.abs(18 - 10) && Math.abs(18 - 10) < Math.abs(-1 - 10))],
  ['flowers', 'More than two answers', 'three, two and one, for example, become sixty seven, twenty four and nine percent', () => { const e = [3, 2, 1].map(Math.exp), all = e.reduce((a, b) => a + b); assert.deepEqual(e.map((v) => percent(v / all)), [67, 24, 9]); }],
  ['clusters', 'Join, then move', 'two, four and nine, the middle is five', () => near((2 + 4 + 9) / 3, 5)],
  ['phases', 'When to stop', 'eight, five, four, five, six. Stop when it has not improved for several epochs, and keep the weights of the best epoch, here the third', () => near([8, 5, 4, 5, 6].indexOf(4) + 1, 3)],
  ['faces', 'The two errors of liveness', 'no photo passes but twenty percent of masks do, an average of ten', () => near((0 + 20) / 2, 10)],
  ['digits', 'Ten answers at once', 'eighty percent seven, fifteen percent one, and five percent all the others', () => near(80 + 15 + 5, 100)],
  ['squeeze', 'Copying, the hard way', 'sixty four numbers, and only two', () => assert.equal(LESSONS.TRAINED.find((l) => l.key === 'squeeze').defaults.code, 2)],
  ['meanings', 'Direction matters', 'Four and one lies in the same direction as eight and two', () => near(4 / 1, 8 / 2)],
  ['mood', 'A weight for every word', 'Great food but slow comes to plus one', () => near(3 + 0 + 0 - 2, 1)],
  ['attention', 'Shares that add up to one', 'five for Ann, ninety for Ben and five for Cem', () => near(5 + 90 + 5, 100)],
  ['attention', 'Shares that add up to one', 'Three, seven and five apples then give six point seven', () => near(3 * 0.05 + 7 * 0.9 + 5 * 0.05, 6.7)],
  ['maze', 'Patience', 'from a hundred to ninety, and then to eighty one', () => { const { patience } = LESSONS.TRAINED.find((l) => l.key === 'maze').defaults; near(patience, 0.9); near(100 * patience * patience, 81); }],
  ['maze', 'Learning from reward', 'every move costs a hundredth of a point', () => near(new Maze({ maze: 'open' }).go([0, 0], 0).reward, -0.01)],
  ['hanoi', 'The notebook (Q-learning)', 'the best guess there is two, the new guess is three', () => near(1 + 2, 3)],
  ['chess', 'What a position is worth', 'nine and the others to six, you are three ahead', () => near(9 - 6, 3)],
  ['diffusion', 'Guessing the noise', 'we added eight and it guesses five, it is three too low', () => near(8 - 5, 3)],
  ['nextword', 'How far back it can see', 'here three to begin with', () => assert.equal(LESSONS.TRAINED.find((l) => l.key === 'nextword').defaults.context, 3)],
];
for (const [lesson, term, words, check] of SUMS) test(`${lesson}, ${term}: the numbers in the example are right`, () => { assert.ok(say(lesson, term).includes(words), say(lesson, term)); check(); });

test('the young ones get the numbers of a mistake and of the points too', () => {
  assert.match(CONCEPTS['line@3'].find((i) => i.term === 'How far off?').say, /costs ten coins[\s\S]*says seven[\s\S]*three coins too few/);
  assert.match(CONCEPTS['mood@4'].find((i) => i.term === 'Points for words').say, /Great gets two plus points/);
});

test('a page that names a score, a rate, a chance or an error also gives one in numbers', () => {
  const number = /\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|half|tenths?|percent)\b/g;
  const PAGES = { basics: ['Training', 'The real test'], line: ['How far off is a guess?', 'The guess to beat', 'Did the size help?', 'Walking downhill'], boundary: ['A chance, not a verdict', 'The bend'], tree: ['Asking too much', 'A forest votes'], clusters: ['How many groups'],
    phases: ['What to watch', 'What to correct', 'The final test'], outcomes: ['Precision', 'Recall', 'The F1 score', 'When the answer is a number'], thresholds: ['From a score to yes or no', 'Moving the threshold', 'The ROC curve', 'The area under the curve', 'The equal error rate', 'The false positive rate', 'The false negative rate'],
    graphs: ['Precision against recall', 'Graphs that mislead'], digits: ['Pooling', 'The error, and each correction', 'Overfitting', 'Something a little different'], squeeze: ['Its own teacher'], finding: ['One box for each thing', 'When is a box right?'], faces: ['A face as numbers', 'The false accept', 'The false reject', 'Both rates belong together'],
    attention: ['Queries and keys'], maze: ['Four notes for every square'], gan: ['Taking turns'], nextword: ['One word at a time', 'Temperature'], rag: ['Finding by meaning'], project: ['A simple baseline first', 'Train and compare', 'Keeping watch'] };
  for (const [lesson, terms] of Object.entries(PAGES)) for (const term of terms) assert.ok((say(lesson, term).match(number) || []).length >= 2, `${lesson}, ${term}: ${say(lesson, term)}`);
});

test('the worked examples write their numbers on the stage', () => {
  const plain = ['It falls, so', 'Mix the two', 'Then up is', 'Is the petal', 'After three', 'This point', 'Both fall', 'Measure the first', 'For the word bank', 'It needs a bit', 'Each dial', 'If seven of ten'];
  for (const [sentence, scene] of Object.entries(EXAMPLES)) {
    assert.equal(SCENES[sentence], scene, sentence);
    if (!plain.some((p) => sentence.startsWith(p))) assert.ok(scene.some((a) => /\d/.test(a.text || '')), sentence);
  }
});
