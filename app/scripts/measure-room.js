// Where is there room to do better than the standard settings of a lesson? Trains it with one and with two settings changed, puts each
// model to the same test (core/exam.js), and prints those that are better with the first luck and with a second one as well.
//   node scripts/measure-room.js boundary        ONE=1 node scripts/measure-room.js diffusion    only single changes
const { BY_KEY } = require('../lessons');
const { fixedIn } = require('../core/tune');
const { EXAM, compare, examine, percent } = require('../core/exam');
const { stepsOf } = require('../core/length');

const key = process.argv[2], lesson = BY_KEY[key], free = lesson.settings.filter((s) => !fixedIn(key).includes(s.key));
const singles = free.flatMap((s) => (s.options ? Object.keys(s.options) : s.values).filter((v) => v !== lesson.defaults[s.key]).map((v) => ({ [s.key]: v })));
const mixes = [...singles, ...(process.env.ONE ? [] : singles.flatMap((a, i) => singles.slice(i + 1).filter((b) => Object.keys(a)[0] !== Object.keys(b)[0]).map((b) => ({ ...a, ...b }))))];
const run = (change, seed) => { const settings = { ...lesson.defaults, ...change }, sim = lesson.create(settings, seed), steps = stepsOf(lesson, settings); while (!sim.finished && sim.steps < steps) sim.step(); return examine(key, sim); };
const standard = [run({}, 1), run({}, 2)], tell = (r) => `${percent(r.accuracy)} ${EXAM[key].error.format(r.error)}`;
const rows = mixes.map((change) => { const a = run(change, 1), how = compare(key, a, standard[0]); const b = how > 0 ? run(change, 2) : null; return { change, a, b, both: how > 0 && compare(key, b, standard[1]) > 0 }; });
const best = rows.filter((r) => r.both).sort((x, y) => (Object.keys(x.change).length - Object.keys(y.change).length) || compare(key, y.a, x.a));
console.log(`${key}: standard ${standard.map(tell).join(' | ')}. Better with both lucks: ${best.length} of ${mixes.length}, ${best.filter((r) => Object.keys(r.change).length === 1).length} of them by one change`);
for (const r of best.slice(0, 6)) console.log(`   ${JSON.stringify(r.change)}  ${tell(r.a)} | ${tell(r.b)}`);
