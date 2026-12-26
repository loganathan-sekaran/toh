// The way through the app: levels from simple to complex, and the lessons in each.
const { TRAINED } = require('./lessons');

const LEVELS = [
  { name: 'Start here', about: 'No experience needed. Two short classes, nothing to set up.' },
  { name: 'Level 1: First models', about: 'One neuron, then a few. Predicting, sorting and grouping.' },
  { name: 'Level 2: Pictures', about: 'Networks that look at pictures.' },
  { name: 'Level 3: Language', about: 'Letters, words and what they mean.' },
  { name: 'Level 4: Learning by doing', about: 'No right answers given, only rewards and costs.' },
  { name: 'Level 5: Making new things', about: 'Networks that create.' },
  { name: 'Level 6: How chatbots work', about: 'The ideas behind large language models, in miniature.' },
];

// Lessons with screens of their own. The rest come from lessons/, which say their level.
const OWN = [
  { key: 'basics', level: 0, place: 0, name: 'The basics', kind: 'A class', about: 'What AI is and how a machine learns, in nine short steps with a quiz.' },
  { key: 'networks', level: 0, place: 0, name: 'Which network when?', kind: 'A guide', about: 'The kinds of network, what data each suits, and how to choose between them.' },
  { key: 'digits', level: 2, place: 0, name: 'Handwritten digits', kind: 'Recognising pictures', about: 'A convolutional network learns to read digits. See its filters form.' },
  { key: 'river', level: 4, place: 2, name: 'River crossing', kind: 'Reinforcement learning', about: 'The farmer, wolf, goat and cabbage. A puzzle where memorising is enough.' },
  { key: 'hanoi', level: 4, place: 2, name: 'Tower of Hanoi', kind: 'Reinforcement learning', about: 'A network finds the rule on small towers and uses it on big ones.' },
];
// In the order they are taught. `place` puts a lesson before (0) or after (2) those of lessons/ on its level.
const place = (l) => 10 * l.level + (l.place === undefined ? 1 : l.place);
const LESSONS = [...OWN, ...TRAINED].sort((a, b) => place(a) - place(b));
const COMING = ['Next letter', 'Word meanings', 'Happy or sad?', 'Where to look (attention)', 'How chatbots work', 'Make your own'];

// A lesson counts as done when its quiz has been passed with at least this share right.
const PASS = 5 / 6;
const passed = (best) => !!best && best.right / best.of >= PASS - 1e-9;

module.exports = { LEVELS, LESSONS, COMING, passed };
