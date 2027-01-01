// The way through the app: levels from simple to complex, and the lessons in each.
const { TRAINED } = require('./lessons');
const { passed } = require('./core/journey');
const { lockedOf } = require('./core/stars');
const { COURSES } = require('./courses');
const { EASY_LEVELS, NONE, describe, doubled, hasWords, keyFor, knownAt, isEasy, titleFor, number, onPath: ofAge, schoolLesson, startAt } = require('./classes');
const { needless } = require('./classes/stages');

const LEVELS = [
  { name: 'Start here', about: 'No experience needed. Short lessons, nothing to set up.' },
  { name: 'Layer 1: First models', about: 'One neuron, then a few. Predicting, sorting and grouping.' },
  { name: 'Layer 2: Pictures', about: 'Networks that look at pictures.' },
  { name: 'Layer 3: Language', about: 'Letters, words and what they mean.' },
  { name: 'Layer 4: Learning by doing', about: 'No right answers given, only rewards and costs.' },
  { name: 'Layer 5: Making new things', about: 'Networks that create.' },
  { name: 'Layer 6: How chatbots work', about: 'The ideas behind large language models, in miniature.' },
  { name: 'Layer 7: Real projects', about: 'How models are built outside this app: the steps, the tools, and doing it responsibly.' },
];

// Lessons with screens of their own. The rest come from lessons/, which say their level.
const OWN = [
  { key: 'basics', level: 0, place: 0, name: 'The basics', kind: 'A short lesson', about: 'What AI is and how a machine learns, in ten short steps with a quiz.' },
  ...COURSES.filter((l) => l.level === 0),
  { key: 'networks', level: 1, place: 2, name: 'Which network when?', kind: 'A guide', about: 'The kinds of network, what data each suits, and how to choose between them.' },
  { key: 'digits', level: 2, place: 0, name: 'Handwritten digits', kind: 'Recognising pictures', about: 'A convolutional network learns to read digits. See its filters form.' },
  { key: 'river', level: 4, place: 2, name: 'River crossing', kind: 'Reinforcement learning', about: 'The farmer, wolf, goat and cabbage. A puzzle where memorising is enough.' },
  ...COURSES.filter((l) => l.level > 0),
  { key: 'hanoi', level: 4, place: 2, name: 'Tower of Hanoi', kind: 'Reinforcement learning', about: 'A network finds the rule on small towers and uses it on big ones.' },
];
// In the order they are taught. `place` puts a lesson before (0) or after (2) those of lessons/ on its level.
// The first layer goes from daily life to the data: where AI is met, when it is needed, the numbers it is
// judged by, and only then what it learns from. The kinds of network come after the first models, when a
// neuron and a layer have been seen.
const FIRST = ['basics', 'around', 'rules', 'numbers', 'data', 'cleaning', 'prompts'];
const place = (l) => 10 * l.level + (l.place === undefined ? 1 : l.place) + Math.max(0, FIRST.indexOf(l.key)) / 10;
const LESSONS = [...OWN, ...TRAINED].sort((a, b) => place(a) - place(b));

// The way for one learner: its lessons in order, where it begins, and the names of its levels. What a grown-up
// `knows` already, or has at school, is left out (`spare`) and waits with the lessons for `later`. `known` says
// which plain questions of a quiz are left out: see `plain` in quiz-tools.js.
function wayFor({ grade, part, knows }) {
  // a lesson without words for the youngest classes is not shown to them
  const own = number(grade) >= 0, spare = own ? doubled(grade) : needless(knows), onPath = (key) => ofAge(key, grade) && !spare.includes(key), all = own ? [schoolLesson(grade), ...LESSONS.filter((l) => hasWords(l.key, grade)).map((l) => describe(l, grade))] : LESSONS;
  const lessons = all.filter((l) => onPath(l.key)), start = startAt(part || 0, lessons);
  const easy = isEasy(grade);
  return { grade: grade || NONE, known: own ? knownAt(grade) : knows || [], spare, lessons, later: all.filter((l) => !onPath(l.key)), start, easy, levels: easy ? EASY_LEVELS.map((name) => ({ name, about: null })) : LEVELS, key: (lesson) => keyFor(lesson, grade), title: (lesson, usual) => titleFor(lesson, grade, usual) };
}

// The lesson to go on with after `key`: the next one on the way that is not passed yet, or else one
// that was left out before. Null when all of them are passed.
function nextAfter(way, key, progress) {
  const at = way.lessons.findIndex((l) => l.key === key), open = (l) => l.key !== key && !passed(progress[way.key(l.key)]);
  return way.lessons.slice(at + 1).find(open) || way.lessons.slice(way.start).find(open) || way.lessons.find(open) || null;
}

// The same, for the button that leads on: never a lesson that the home screen keeps locked. Where an earlier lesson still
// holds up the way, that one comes next. `owed(key)` says what a lesson asks for besides its quiz (see core/owed.js).
function nextOpen(way, key, progress, need, owed) {
  const next = nextAfter(way, key, progress), { locked, gate } = lockedOf(way.lessons.map((l) => ({ key: way.key(l.key), ready: !owed(l.key) })), progress, need, way.start);
  return next && gate && gate.key !== way.key(key) && locked.has(way.key(next.key)) ? way.lessons.find((l) => way.key(l.key) === gate.key) : next;
}

// What core/certificates.js needs to know of a way.
const certifiable = (way) => [way.lessons.map((l) => ({ key: way.key(l.key), level: l.level })), way.grade !== NONE];

// The lessons that are ideas and a quiz, with nothing to train: { key: name }.
const PLAIN = Object.fromEntries(LESSONS.filter((l) => ['basics', 'networks'].includes(l.key) || COURSES.includes(l)).map((l) => [l.key, l.name]));

// Whether a lesson has a model that is trained in it.
const trains = (key) => !PLAIN[key] && LESSONS.some((l) => l.key === key);

module.exports = { PLAIN, LEVELS, LESSONS, certifiable, nextAfter, nextOpen, passed, trains, wayFor };
