// Re-measures the numbers quoted in the design notes of the lessons in lessons/.
//   node scripts/measure-lessons.js boundary                          the defaults
//   node scripts/measure-lessons.js boundary units=0 units=8,layers=2  each with these changes
//   SEEDS=20 STEPS=900 node scripts/measure-lessons.js ...             more runs, or longer ones
// Prints the lowest, middle and highest value of each score over the runs.
const { BY_KEY } = require('../lessons');

const [key, ...changes] = process.argv.slice(2), lesson = BY_KEY[key];
const seeds = Number(process.env.SEEDS || 10), steps = Number(process.env.STEPS || lesson.steps);
const parsed = (text) => (text === '' || Number.isNaN(Number(text)) ? text : Number(text));
for (const change of changes.length ? changes : ['']) {
  const settings = { ...lesson.defaults, ...Object.fromEntries(change.split(',').filter(Boolean).map((p) => { const [k, v] = p.split('='); return [k, parsed(v)]; })) };
  const results = [], taken = [];
  for (let seed = 1; seed <= seeds; seed++) {
    const sim = lesson.create(settings, seed);
    for (let i = 0; i < steps && !sim.finished; i++) sim.step();
    results.push(sim.scores()); taken.push(sim.steps);
  }
  const line = Object.keys(results[0]).map((k) => { const v = results.map((r) => r[k]).sort((a, b) => a - b); return `${k} ${[v[0], v[v.length >> 1], v[v.length - 1]].map((x) => +x.toFixed(3)).join(' / ')}`; });
  console.log(`${change || 'defaults'}  (${Math.min(...taken)}-${Math.max(...taken)} steps)  ${line.join('   ')}`);
}
