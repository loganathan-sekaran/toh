// Who is learning. Everybody is asked for the stage of life they are in, because someone who is new to AI
// need not be new to anything else. Schools are named and counted differently in every country, so nothing
// here speaks of a class, a grade, a standard or a high school: children give their age, and the age finds
// the texts and the maths that fit (`grade` in index.js, which nobody sees).
//
// `ages` are the ages a stage is chosen for: then the age is asked next. `grown`: what somebody knows
// already is asked instead, and then how much they know about AI.
const STAGES = [
  { key: 'small', name: 'A small child', about: 'Before school, about 3 to 5 years old.', ages: [5] },
  { key: 'primary', name: 'At primary school', about: 'About 6 to 11 years old.', ages: [6, 7, 8, 9, 10, 11] },
  { key: 'secondary', name: 'At secondary school', about: 'About 12 to 18 years old.', ages: [12, 13, 14, 15, 16, 17, 18] },
  { key: 'college', name: 'At college or university', about: 'Or in training for a job.', grown: true },
  { key: 'work', name: 'Finished with studies', about: 'Working, at home or retired.', grown: true },
];
// What grown-ups may know already, and the lessons each of these makes needless. Such a lesson leaves the way
// and waits on the page for extra lessons. `usual`: chosen to begin with.
const KNOWN = [
  { key: 'maths', name: 'School maths', about: 'Percentages, averages and charts.', lessons: ['numbers'], usual: true },
  { key: 'software', name: 'Writing software', about: 'Giving a computer rules, step by step.', lessons: ['rules'] },
  { key: 'chatbots', name: 'Using AI chatbots', about: 'Asking so that the answer is useful.', lessons: ['prompts'] },
];

// The ages of the thirteen sets of texts: 5 and younger, 6, 7 ... 16, and 17 to 18.
const FIRST_AGE = 5, LAST = 12;
const gradeFor = (age) => { const n = Math.max(0, Math.min(LAST, age - FIRST_AGE)); return n === 0 ? 'kg' : String(n); };
const ageOf = (grade) => FIRST_AGE + (grade === 'kg' ? 0 : Number(grade));
const ageName = (grade) => (grade === 'kg' ? 'Up to 5 years old' : Number(grade) === LAST ? 'Age 17 to 18' : `Age ${ageOf(grade)}`);

// The stage of a learner. Someone who chose a school class before this was asked has one by their age.
// Null when it has to be asked.
function stageOf({ stage, grade }) {
  if (stage) return stage;
  if (grade !== 'kg' && !(Number(grade) >= 1)) return null;
  return STAGES.find((s) => s.ages && s.ages.includes(ageOf(grade))).key;
}
const isGrown = (stage) => STAGES.some((s) => s.key === stage && s.grown);
// The lessons that somebody who knows these things does not need.
const needless = (knows) => KNOWN.filter((k) => (knows || []).includes(k.key)).flatMap((k) => k.lessons);

module.exports = { KNOWN, STAGES, ageName, ageOf, gradeFor, isGrown, needless, stageOf };
