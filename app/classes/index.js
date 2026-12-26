// What each class gets, from KG to 12: its own way through the lessons, the words that fit it,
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
// class has its own progress. Without a class (a grown-up) it is just `maze`.
const { EASY } = require('./easy');
const { SCHOOL } = require('./school');
const { DEEPER } = require('./deeper');

const CLASSES = ['kg', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12'];
const NONE = 'none'; // "I am not at school"
const nameOf = (grade) => (grade === 'kg' ? 'KG' : `Class ${grade}`);
const number = (grade) => CLASSES.indexOf(grade); // KG is 0, or -1 without a class
const isEasy = (grade) => number(grade) >= 0 && number(grade) <= 5;
const isSmall = (grade) => number(grade) >= 0 && number(grade) <= 2;

// The class in which each lesson joins the way. The others can still be opened from the home screen.
const FROM = {
  basics: 0, clusters: 0, mood: 0, maze: 0, hanoi: 0, flowers: 0, digits: 1, letters: 2, river: 2, line: 3, nextword: 3, tokens: 4, boundary: 4,
  chess: 3, networks: 5, meanings: 5, gan: 5, squeeze: 7, rag: 7, agent: 7, attention: 8,
};
const onPath = (lesson, grade) => number(grade) < 0 || lesson === 'school' || number(grade) >= FROM[lesson];

const keyFor = (lesson, grade) => (number(grade) < 0 ? lesson : `${lesson}@${grade}`);
const baseOf = (key) => key.split('@')[0];
const gradeOf = (key) => key.split('@')[1] || NONE;
const questionsIn = (grade) => (grade === 'kg' ? 3 : isSmall(grade) ? 4 : isEasy(grade) ? 5 : 6);

// The words for the youngest, or those of the next step where a lesson has none for them.
const easyText = (lesson, grade) => EASY[lesson][isSmall(grade) && EASY[lesson].small ? 'small' : 'young'];

// Adds the texts and questions of every class to those written for everybody.
function addIdeas(concepts) {
  const plain = Object.keys(concepts);
  for (const grade of CLASSES) {
    concepts[keyFor('school', grade)] = SCHOOL[grade].ideas;
    for (const lesson of plain) {
      const n = number(grade), more = n >= 11 ? [DEEPER[lesson].twelve.idea] : n >= 9 ? [DEEPER[lesson].ten.idea] : [];
      concepts[keyFor(lesson, grade)] = isEasy(grade) ? easyText(lesson, grade).ideas : [...concepts[lesson], ...more];
    }
  }
}
function addQuestions(bank) {
  const plain = Object.keys(bank);
  for (const grade of CLASSES) {
    const { sums, quiz } = SCHOOL[grade], n = number(grade);
    bank[keyFor('school', grade)] = [...sums, ...quiz];
    // a question with the numbers of this class, in every other quiz too
    const count = (random) => ({ ...sums[Math.floor(random() * sums.length)](random), idea: null });
    for (const lesson of plain) {
      const more = n >= 11 ? [DEEPER[lesson].twelve.quiz] : n >= 9 ? [DEEPER[lesson].ten.quiz] : [];
      bank[keyFor(lesson, grade)] = [...(isEasy(grade) ? easyText(lesson, grade).quiz : [...bank[lesson], ...more]), count];
    }
  }
}

// How a lesson is called on the home screen.
function describe(lesson, grade) {
  if (!isEasy(grade)) return lesson;
  return { ...lesson, name: EASY[lesson.key].name, about: EASY[lesson.key].about, kind: null };
}
const schoolLesson = (grade) => ({ key: 'school', level: 0, place: -1, name: SCHOOL[grade].name, about: SCHOOL[grade].about, kind: isEasy(grade) ? null : `Maths of ${nameOf(grade).toLowerCase()}` });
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
const startAt = (part, way) => Math.floor(way.length / 3 * part);

// Its name for a class, in a lesson's title.
const titleFor = (lesson, grade, usual) => (lesson === 'school' ? SCHOOL[grade].name : isEasy(grade) ? EASY[lesson].name : usual);
// What a voice can read: without the little pictures.
const spoken = (text) => text.replace(/\d\uFE0F?\u20E3/g, '').replace(/[\u2190-\u2BFF\uD800-\uDFFF\uFE0F\u200D\u20E3]/g, '').replace(/\s+/g, ' ').trim();

module.exports = { CLASSES, NONE, EASY_LEVELS, TEST, addIdeas, addQuestions, band, baseOf, describe, gradeOf, isEasy, isSmall, keyFor, nameOf, number, onPath, placement, questionsIn, schoolLesson, spoken, startAt, testLessons, titleFor, watchFor };
