// What each learner gets. Who is learning is asked first (see stages.js): a child gives an age, which stands
// for a class below. The others say how much they know about AI, in one of five levels, and read the full
// text. LEVELS are below. For a child there is a class instead, from KG to 12, with its own way through the lessons, the words that fit it,
// a lesson with the maths of that class, and the length of its quizzes.
//
//   classes   words                          tabs in a lesson
//   KG to 2   three short ideas, read aloud  Ideas, Watch, Quiz
//   3 to 5    four short ideas               Ideas, Watch, Quiz
//   6 to 8    the full text                  all
//   9, 10     the full text and one more     all
//   11, 12    the full text and one more     all
//
// Everything a class reads or answers is stored under `lesson@class`, such as `maze@7`, so each
// class has its own progress. The first three levels share the plain keys, such as `maze`. The last
// two get both deeper ideas in every lesson, under `maze@depth`.
const { EASY } = require('./easy');
const { SCHOOL } = require('./school');
const { DEEPER } = require('./deeper');
const { INTROS } = require('../intros');
const { ageName } = require('./stages');

const CLASSES = ['kg', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12'];
const NONE = 'none', DEPTH = 'depth';
// `rating` pitches the starting test and the first lesson, from 0 to 10. A beginner needs no test.
const LEVELS = [
  { key: 'new', name: 'I am new', about: 'Start from the very beginning.', set: NONE, rating: 0 },
  { key: 'learning', name: 'I am just learning', about: 'I have heard of a few things.', set: NONE, rating: 3 },
  { key: 'some', name: 'I have some experience', about: 'I know the basics and have tried things out.', set: NONE, rating: 5 },
  { key: 'depth', name: 'I want to learn in depth', about: 'With the maths behind every lesson.', set: DEPTH, rating: 7 },
  { key: 'expert', name: 'I have expertise', about: 'Test me, and start at a high level.', set: DEPTH, rating: 10 },
];
const CHILD = 'child'; // chose a class
// How the choice is called on the home screen and in the settings.
const choiceName = ({ grade, level }) => (number(grade) >= 0 ? nameOf(grade) : (LEVELS.find((l) => l.key === level) || LEVELS[0]).name);
// Someone who changes between the plain and the deep text keeps the quizzes they passed and the
// ideas they heard. Returns what to add to `kept`, a list of values by lesson.
function carry(kept, from, to) {
  if (from === to || number(from) >= 0 || number(to) >= 0) return {};
  const out = {};
  for (const [key, value] of Object.entries(kept)) if (gradeOf(key) === from) { const other = keyFor(baseOf(key), to); if (kept[other] === undefined) out[other] = typeof value === 'object' ? { ...value, carried: true } : value; }
  return out;
}
// in years, because schools count their classes differently in every country
const nameOf = ageName;
const number = (grade) => CLASSES.indexOf(grade); // KG is 0, or -1 without a class
const isEasy = (grade) => number(grade) >= 0 && number(grade) <= 5;
const isSmall = (grade) => number(grade) >= 0 && number(grade) <= 2;

// The class in which each lesson joins the way. The others can still be opened from the home screen.
const FROM = {
  basics: 0, clusters: 0, mood: 0, maze: 0, hanoi: 0, flowers: 0, digits: 1, letters: 2, river: 2, line: 3, nextword: 3, tokens: 4, boundary: 4,
  chess: 3, networks: 5, meanings: 5, gan: 5, diffusion: 6, tree: 5, squeeze: 7, rag: 7, agent: 7, attention: 8,
  data: 3, cleaning: 6, trust: 6, project: 8, tools: 8,
};
for (const lesson of require('../more').MORE) FROM[lesson.course.key] = lesson.from;
const onPath = (lesson, grade) => number(grade) < 0 || lesson === 'school' || number(grade) >= FROM[lesson];
// What pupils know from school. From 12 on, their own lesson has percentages and averages, so that "Numbers you
// need" would say it twice. From 13 on, a plain sum with percentages is no question any more.
const doubled = (grade) => (number(grade) >= 7 ? ['numbers'] : []);
const knownAt = (grade) => (number(grade) >= 8 ? ['maths'] : []);

const keyFor = (lesson, grade) => (number(grade) < 0 && grade !== DEPTH ? lesson : `${lesson}@${grade}`);
const baseOf = (key) => key.split('@')[0];
const gradeOf = (key) => key.split('@')[1] || NONE;
// How fast Pico speaks: as chosen, and before that more slowly to the younger classes.
const speedOf = (rate, grade) => rate || (isSmall(grade) ? 'slower' : isEasy(grade) ? 'gentle' : 'normal');
const questionsIn = (grade) => (grade === 'kg' ? 3 : isSmall(grade) ? 4 : isEasy(grade) ? 5 : 6);

// The words for the youngest, or those of the next step where a lesson has none for them.
const easyText = (lesson, grade) => EASY[lesson][isSmall(grade) && EASY[lesson].small ? 'small' : 'young'];

// Whether a lesson has words for a class. Some are not written for KG to class 5.
const hasWords = (lesson, grade) => !isEasy(grade) || !!EASY[lesson];

// Adds the texts and questions of every class to those written for everybody.
function addIdeas(concepts) {
  const plain = Object.keys(concepts);
  // every lesson begins with what it is about and why it matters (see intros.js)
  for (const lesson of plain) concepts[lesson] = [INTROS.full[lesson], ...concepts[lesson]];
  for (const grade of CLASSES) {
    concepts[keyFor('school', grade)] = [INTROS.school[grade], ...SCHOOL[grade].ideas];
    for (const lesson of plain.filter((l) => hasWords(l, grade))) {
      const n = number(grade), more = n >= 11 ? [DEEPER[lesson].twelve.idea] : n >= 9 ? [DEEPER[lesson].ten.idea] : [];
      concepts[keyFor(lesson, grade)] = isEasy(grade) ? [INTROS.young[lesson], ...easyText(lesson, grade).ideas] : [...concepts[lesson], ...more];
    }
  }
  for (const lesson of plain) concepts[keyFor(lesson, DEPTH)] = [...concepts[lesson], DEEPER[lesson].ten.idea, DEEPER[lesson].twelve.idea];
}
function addQuestions(bank) {
  const plain = Object.keys(bank);
  for (const grade of CLASSES) {
    const { sums, quiz } = SCHOOL[grade], n = number(grade);
    bank[keyFor('school', grade)] = [...sums, ...quiz];
    // a question with the numbers of this class, in every other quiz too
    const count = (random) => ({ ...sums[Math.floor(random() * sums.length)](random), idea: null });
    for (const lesson of plain.filter((l) => hasWords(l, grade))) {
      const more = n >= 11 ? [DEEPER[lesson].twelve.quiz] : n >= 9 ? [DEEPER[lesson].ten.quiz] : [];
      bank[keyFor(lesson, grade)] = [...(isEasy(grade) ? easyText(lesson, grade).quiz : [...bank[lesson], ...more]), count];
    }
  }
  for (const lesson of plain) bank[keyFor(lesson, DEPTH)] = [...bank[lesson], DEEPER[lesson].ten.quiz, DEEPER[lesson].twelve.quiz];
}

// How a lesson is called on the home screen.
function describe(lesson, grade) {
  if (!isEasy(grade)) return lesson;
  return { ...lesson, name: EASY[lesson.key].name, about: EASY[lesson.key].about, kind: null };
}
const schoolLesson = (grade) => ({ key: 'school', level: 0, place: -1, name: SCHOOL[grade].name, about: SCHOOL[grade].about, kind: isEasy(grade) ? null : `Maths for ${nameOf(grade).toLowerCase()}` });
const watchFor = (lesson) => (EASY[lesson] || {}).watch;

const EASY_LEVELS = ['Start here', 'Sorting and guessing', 'Pictures', 'Words', 'Games and puzzles', 'Making new things', 'Clever chatbots'];

// ---- Where to begin. The learner says how much they know, from 0 to 10, and answers a small
// test pitched at that. Both together choose the first lesson.
const TEST = (grade) => (grade === 'kg' ? 3 : 5);
const band = (rating) => (rating <= 3 ? 0 : rating <= 6 ? 1 : 2); // low, medium, high
// The lessons the test asks about: from the part of the way that fits the rating.
function testLessons(rating, way) {
  const third = way.length / 3, b = band(rating);
  return way.slice(Math.floor(third * b), Math.max(Math.floor(third * b) + 1, Math.ceil(third * (b + 1))));
}
// The part of the way to begin in, 0, 1 or 2. Doing well keeps the rating, doing very well after
// a low rating lifts it, and doing badly lowers it.
function placement(rating, right, of) {
  const b = band(rating), share = right / of;
  if (share >= 0.8) return share === 1 && b < 2 ? b + 1 : b;
  return share >= 0.5 ? Math.max(0, b - 1) : 0;
}
// It is the first lesson of a layer, because the later ones of a layer build on it: the layer that lies at a
// third or two thirds of the way, or the next one where that is still the very first layer.
function startAt(part, way) {
  const about = Math.floor(way.length / 3 * part);
  if (about === 0) return 0;
  const begins = way.map((l, i) => i).filter((i) => i > 0 && way[i].level !== way[i - 1].level);
  return begins.filter((i) => i <= about).pop() || begins[0] || about;
}

// Its name for a class, in a lesson's title.
const titleFor = (lesson, grade, usual) => (lesson === 'school' ? SCHOOL[grade].name : isEasy(grade) ? EASY[lesson].name : usual);
// What a voice can read: without the little pictures.
const spoken = (text) => text.replace(/\d\uFE0F?\u20E3/g, '').replace(/[\u2190-\u2BFF\uD800-\uDFFF\uFE0F\u200D\u20E3]/g, '').replace(/\s+/g, ' ').trim();

module.exports = { CHILD, CLASSES, DEPTH, LEVELS, NONE, carry, choiceName, EASY_LEVELS, TEST, addIdeas, addQuestions, band, baseOf, describe, doubled, gradeOf, hasWords, isEasy, isSmall, keyFor, knownAt, nameOf, number, onPath, placement, questionsIn, schoolLesson, speedOf, spoken, startAt, testLessons, titleFor, watchFor };
