// How often does the first advice help? Trains a lesson with settings that were changed at random, follows the first advice, and puts both
// models to the same test.   node scripts/measure-advice.js boundary 40
const { BY_KEY } = require('../lessons');
const { adviceOf, shapeOf } = require('../core/advice');
const { compare, examine } = require('../core/exam');
const { fixedIn } = require('../core/tune');
const { stepsOf } = require('../core/length');
const { seededRandom } = require('../core/nn');

const key = process.argv[2], tries = Number(process.argv[3] || 40), lesson = BY_KEY[key], random = seededRandom(5), main = lesson.measures.find((m) => m.main), free = lesson.settings.filter((s) => !fixedIn(key).includes(s.key));
const train = (settings, seed) => { const sim = lesson.create(settings, seed), marks = [sim.scores()], steps = stepsOf(lesson, settings), every = Math.max(1, Math.round(steps / 40)); while (!sim.finished && sim.steps < steps) { sim.step(); if (sim.steps % every === 0) marks.push(sim.scores()); } return { settings, result: examine(key, sim), shape: shapeOf(marks, main) }; };
const pick = (list) => list[Math.floor(random() * list.length)], told = {};
for (let k = 0; k < tries; k++) {
  const settings = { ...lesson.defaults }; for (let i = 0; i < 2; i++) { const s = pick(free); settings[s.key] = pick(s.options ? Object.keys(s.options) : s.values); }
  const run = train(settings, k + 1), [first] = adviceOf(key, run), name = first ? first.issue : '(nothing to say)'; told[name] = told[name] || { better: 0, same: 0, worse: 0 };
  if (!first) { const usual = train(lesson.defaults, k + 1); told[name][compare(key, usual.result, run.result) > 0 ? 'worse' : 'same']++; continue; }
  const how = compare(key, train({ ...settings, ...first.change }, k + 1).result, run.result); told[name][how > 0 ? 'better' : how < 0 ? 'worse' : 'same']++;
}
console.log(key); for (const [name, n] of Object.entries(told)) console.log(`   ${name}: better ${n.better}, same ${n.same}, worse ${n.worse}`);
