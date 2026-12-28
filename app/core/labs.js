// The labs of the lessons (see labs.js): how a run of one lab is laid out and how it is scored. A lab is scored
// by its accuracy, as a model is: the share of first answers that were right. It earns stars of its own,
// apart from those of the quiz, and the labs have badges of their own.
const { seededRandom } = require('./digits');
const { starsOf } = require('./stars');

// The same order for the same seed, so that a run can be said again.
function shuffled(list, seed) {
  const random = seededRandom(seed), out = list.slice();
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}

// What a run of one lab goes through, one thing to decide after the other: the number of a card, or of
// the place in the order that is asked for. The rows of a table keep their order, because a second
// copy of a row can only be seen as one after the first.
function plan(task, seed = 1) {
  const numbers = (task.kind === 'order' ? task.steps : task.cards).map((_, k) => k);
  return task.kind === 'order' || task.columns ? numbers : shuffled(numbers, seed);
}
// The steps of an order task as they are offered: mixed, and never in the right order already.
function offered(task, seed = 1) {
  const numbers = task.steps.map((_, k) => k);
  for (let k = 0; k < 6; k++) { const mix = shuffled(numbers, seed + 7 * k); if (mix.some((n, i) => n !== i)) return mix; }
  return numbers.slice().reverse();
}
// How much there is to get right in a lab: its cards or steps, the rows of a table that need something,
// the new dots a line is tried on, or the ten points of a tuning.
const HANDS_ON = ['fix', 'line', 'tune', 'pairs', 'build', 'teach', 'balance'];
const sizeOf = (task) => (task.kind === 'order' ? task.steps.length : task.kind === 'fix' ? task.cards.filter((card) => card.bin !== 0).length : task.kind === 'line' ? task.test.length : task.kind === 'tune' ? 10 : task.kind === 'pairs' ? task.pairs.length : task.kind === 'build' ? task.slots : task.kind === 'teach' ? task.test.length : task.kind === 'balance' ? task.testA.length : task.cards.length);
// Whether an answer is right: the bin of a card, or the step that comes at this place.
const isRight = (task, item, answer) => (task.kind === 'order' ? answer === item : task.cards[item].bin === answer);

// What was missed in a run of cards or steps, for its result: each with where it belongs, and why.
function missed(task, steps, answers) {
  return steps.filter((item, k) => !isRight(task, item, answers[k])).map((item) => {
    if (task.kind === 'order') return { row: item, ok: false, text: `Step ${item + 1}: ${task.steps[item]}` };
    const card = task.cards[item];
    return { row: item, ok: false, text: `${card.text}${/[.?!)"]$/.test(card.text) ? '' : ':'} ${task.bins[card.bin]}. ${card.why}` };
  });
}

// Accuracy in whole percent, never rounded up to something that was not reached.
const accuracy = (score) => (!score || !score.of ? 0 : Math.floor((100 * score.right) / score.of));
// A lab earns stars as a quiz does: one for more than a third right, two for more than two thirds,
// three for every decision right. It is passed with two stars.
const PASS = 2;
const labPassed = (score) => starsOf(score) >= PASS;
const verdict = (score) => (starsOf(score) === 3 ? 'Every decision was right. Well trained.' : accuracy(score) >= 90 ? 'Very accurate. One or two slips.' : labPassed(score) ? 'A good fit. Look at what you missed and run it again.' : 'Still underfitting: it has learned too little so far. Read the reasons, then run the lab again.');
// The better of two runs stays: the higher accuracy.
const better = (old, fresh) => (!old || accuracy(fresh) > accuracy(old) || (accuracy(fresh) === accuracy(old) && fresh.of > old.of) ? fresh : old);
// Points for a run: a few for each right decision, and double in an advanced lab. A lab pays once a day.
const LAB_POINTS = 4;
const pointsFor = (score, hard = false) => (hard ? 2 : 1) * LAB_POINTS * score.right;
// Whether the labs of a lesson let the next lesson open: one of them has two stars. A lesson without
// labs asks for nothing. `ids` are the names of its labs, `best` the best runs.
const ready = (best = {}, ids = []) => ids.length === 0 || ids.some((id) => labPassed(best[id]));

// The badges of the labs. `best` is { 'lesson:number': { right, of } }, `labs` the names of the labs of
// this learner's way, and `hard` those among them that are advanced. The advanced labs have the
// higher badges.
const LAB_BADGES = [
  { id: 'lab1', name: 'Lab coat', how: 'Pass your first lab with two stars.' },
  { id: 'lab5', name: 'Lab regular', how: 'Pass 5 labs.' },
  { id: 'labSharp', name: 'Sharp eye', how: 'Get three stars in 3 labs.' },
  { id: 'labAll', name: 'Head of the lab', how: 'Pass every lab there is.' },
  { id: 'labLeap', name: 'Leap ahead', how: 'Pass an advanced lab.' },
  { id: 'labMaster', name: 'Lab master', how: 'Pass 5 advanced labs.' },
];
function labBadges(best = {}, labs = [], hard = []) {
  const mine = labs.filter((id) => labPassed(best[id])), leaps = hard.filter((id) => labs.includes(id) && labPassed(best[id])), got = [];
  if (mine.length >= 1) got.push('lab1');
  if (mine.length >= 5) got.push('lab5');
  if (labs.filter((id) => starsOf(best[id]) === 3).length >= 3) got.push('labSharp');
  if (labs.length > 0 && mine.length === labs.length) got.push('labAll');
  if (leaps.length >= 1) got.push('labLeap');
  if (leaps.length >= 5) got.push('labMaster');
  return got;
}
// The advanced labs of a lesson open when its regular labs are passed. `labs` are the labs of the lesson
// ({ id, hard }), `best` the best runs.
const hardOpen = (best = {}, labs = []) => labs.filter((lab) => !lab.hard).every((lab) => labPassed(best[lab.id]));
// How the labs of one lesson stand, for its card: how many there are and how many are passed.
const standing = (best = {}, ids = []) => ({ of: ids.length, passed: ids.filter((id) => labPassed(best[id])).length, tried: ids.filter((id) => best[id]).length });

module.exports = { HANDS_ON, hardOpen, LAB_BADGES, LAB_POINTS, PASS, accuracy, better, isRight, labBadges, labPassed, missed, offered, plan, pointsFor, ready, shuffled, sizeOf, standing, verdict };
