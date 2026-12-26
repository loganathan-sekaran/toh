// The four certificates. Each needs the lessons of all levels up to `upTo` (see path.js), passed in
// their quizzes. The last one needs every quiz without a mistake, in the in-depth lessons.
const { passed } = require('./journey');

const CERTIFICATES = [
  { id: 'beginner', name: 'Beginner completion', upTo: 1, medal: 'level1' },
  { id: 'intermediate', name: 'Intermediate completion', upTo: 3, medal: 'level3' },
  { id: 'advanced', name: 'Advanced completion', upTo: 6, medal: 'level6' },
  { id: 'expert', name: 'Expert completion', upTo: 6, medal: 'all', perfect: true },
];
// How far each one is. `lessons` is [{ key, level }] on the learner's way, `deep` whether these are
// the in-depth ones (a school class has its own maths and counts too). A quiz that was only
// carried over from the plain lessons does not count for the expert.
function standing(lessons, progress, deep) {
  const out = [];
  let before = 0;
  for (const c of CERTIFICATES) {
    const need = lessons.filter((l) => l.level <= c.upTo), flawless = (b) => !!b && b.right === b.of && !b.carried;
    const done = c.perfect ? (deep ? need.filter((l) => flawless(progress[l.key])).length : 0) : need.filter((l) => passed(progress[l.key])).length;
    if (!c.perfect && need.length === before) continue; // a short way may have no lessons for this one
    before = need.length;
    out.push({ ...c, need: need.length, done, reached: need.length > 0 && done === need.length });
  }
  return out;
}

module.exports = { CERTIFICATES, standing };
