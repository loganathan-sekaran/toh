// The way through the app: levels from simple to complex, and the lessons in each.
const { TRAINED } = require('./lessons');
const { passed } = require('./core/journey');
const { COURSES } = require('./courses');
const { EASY_LEVELS, NONE, describe, hasWords, keyFor, isEasy, titleFor, number, onPath, schoolLesson, startAt } = require('./classes');

const LEVELS = [
  { name: 'Start here', about: 'No experience needed. Short lessons, nothing to set up.' },
  { name: 'Level 1: First models', about: 'One neuron, then a few. Predicting, sorting and grouping.' },
  { name: 'Level 2: Pictures', about: 'Networks that look at pictures.' },
  { name: 'Level 3: Language', about: 'Letters, words and what they mean.' },
  { name: 'Level 4: Learning by doing', about: 'No right answers given, only rewards and costs.' },
  { name: 'Level 5: Making new things', about: 'Networks that create.' },
  { name: 'Level 6: How chatbots work', about: 'The ideas behind large language models, in miniature.' },
  { name: 'Level 7: Real projects', about: 'How models are built outside this app: the steps, the tools, and doing it responsibly.' },
];

// Lessons with screens of their own. The rest come from lessons/, which say their level.
const OWN = [
  { key: 'basics', level: 0, place: 0, name: 'The basics', kind: 'A short lesson', about: 'What AI is and how a machine learns, in nine short steps with a quiz.' },
  ...COURSES.filter((l) => l.level === 0),
  { key: 'networks', level: 0, place: 0, name: 'Which network when?', kind: 'A guide', about: 'The kinds of network, what data each suits, and how to choose between them.' },
  { key: 'digits', level: 2, place: 0, name: 'Handwritten digits', kind: 'Recognising pictures', about: 'A convolutional network learns to read digits. See its filters form.' },
  { key: 'river', level: 4, place: 2, name: 'River crossing', kind: 'Reinforcement learning', about: 'The farmer, wolf, goat and cabbage. A puzzle where memorising is enough.' },
  ...COURSES.filter((l) => l.level > 0),
  { key: 'hanoi', level: 4, place: 2, name: 'Tower of Hanoi', kind: 'Reinforcement learning', about: 'A network finds the rule on small towers and uses it on big ones.' },
];
// In the order they are taught. `place` puts a lesson before (0) or after (2) those of lessons/ on its level.
const place = (l) => 10 * l.level + (l.place === undefined ? 1 : l.place);
const LESSONS = [...OWN, ...TRAINED].sort((a, b) => place(a) - place(b));

// The way for one class: its lessons in order, where it begins, and the names of its levels.
function wayFor({ grade, part }) {
  // a lesson without words for the youngest classes is not shown to them
  const own = number(grade) >= 0, all = own ? [schoolLesson(grade), ...LESSONS.filter((l) => hasWords(l.key, grade)).map((l) => describe(l, grade))] : LESSONS;
  const lessons = all.filter((l) => onPath(l.key, grade)), start = startAt(part || 0, lessons);
  const easy = isEasy(grade);
  return { grade: grade || NONE, lessons, later: all.filter((l) => !onPath(l.key, grade)), start, easy, levels: easy ? EASY_LEVELS.map((name) => ({ name, about: null })) : LEVELS, key: (lesson) => keyFor(lesson, grade), title: (lesson, usual) => titleFor(lesson, grade, usual) };
}

// The lesson to go on with after `key`: the next one on the way that is not passed yet, or else one
// that was left out before. Null when all of them are passed.
function nextAfter(way, key, progress) {
  const at = way.lessons.findIndex((l) => l.key === key), open = (l) => l.key !== key && !passed(progress[way.key(l.key)]);
  return way.lessons.slice(at + 1).find(open) || way.lessons.slice(way.start).find(open) || way.lessons.find(open) || null;
}

// What core/certificates.js needs to know of a way.
const certifiable = (way) => [way.lessons.map((l) => ({ key: way.key(l.key), level: l.level })), way.grade !== NONE];

// The lessons that are ideas and a quiz, with nothing to train: { key: name }.
const PLAIN = Object.fromEntries(LESSONS.filter((l) => ['basics', 'networks'].includes(l.key) || COURSES.includes(l)).map((l) => [l.key, l.name]));

module.exports = { PLAIN, LEVELS, LESSONS, certifiable, nextAfter, passed, wayFor };
