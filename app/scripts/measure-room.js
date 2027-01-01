// Is there room to do better than the standard settings of a lesson? Tries every mix of the settings that the learner may turn
// in the challenge (see core/tune.js), with the same luck as the standard run, and prints how often each mix is better.
//   node scripts/measure-room.js boundary        SEEDS=3 node scripts/measure-room.js chess
const { BY_KEY } = require('../lessons');
const { fixedIn } = require('../core/tune');

const lesson = BY_KEY[process.argv[2]], seeds = Number(process.env.SEEDS || 5), main = lesson.measures.find((m) => m.main), fixed = fixedIn(lesson.key);
const free = lesson.settings.filter((s) => !fixed.includes(s.key));
const mixes = free.reduce((all, s) => all.flatMap((mix) => (s.options ? Object.keys(s.options) : s.values).map((v) => ({ ...mix, [s.key]: v }))), [{}]);
const run = (settings, seed) => { const sim = lesson.create({ ...lesson.defaults, ...settings }, seed); while (!sim.finished && sim.steps < lesson.steps) sim.step(); return sim.scores()[main.key]; };
const standard = Array.from({ length: seeds }, (_, i) => run({}, i + 1)), mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
const better = (a, b) => (main.better === 'low' ? a < b : a > b) && main.format(a) !== main.format(b);
console.log(`${lesson.key}: ${main.name}. Standard: ${standard.map(main.format).join(', ')}. May be changed: ${free.map((s) => s.key).join(', ') || 'nothing'}`);
const rows = mixes.map((mix) => { const scores = standard.map((_, i) => run(mix, i + 1)); return { mix, scores, won: scores.filter((v, i) => better(v, standard[i])).length, lost: scores.filter((v, i) => better(standard[i], v)).length, mean: mean(scores.map((v) => (Number.isFinite(v) ? v : 1e9))) }; });
rows.sort((a, b) => (main.better === 'low' ? a.mean - b.mean : b.mean - a.mean));
console.log(`  ${rows.filter((r) => better(r.scores[0], standard[0])).length} of ${rows.length} mixes are better with the first luck`);
for (const r of rows.slice(0, 5)) console.log(`  better ${r.won}, worse ${r.lost} of ${seeds}: ${JSON.stringify(r.mix)}  ${r.scores.map(main.format).join(', ')}`);
