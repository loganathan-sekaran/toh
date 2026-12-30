// How good is a setting, honestly? Several runs with different luck, and of those the middle and the worst.
//   node measure.js ./tree.js Tree steps=40 pattern=ring mistakes=some trees=1 -- questions=1 questions=7 questions=40
// Every model here is made with (settings, seed), learns with step(), and says how it does with scores().
const path = require('path');

const parsed = (text) => (text === '' || Number.isNaN(Number(text)) ? text : Number(text));
const settingsOf = (list) => Object.fromEntries(list.map((one) => one.split('=')).map(([key, value]) => [key, parsed(value)]));
function measure(make, steps, runs = 11) {
  const all = Array.from({ length: runs }, (_, k) => { const sim = make(k + 1); for (let i = 0; i < steps && !sim.finished; i++) sim.step(); return sim.scores(); });
  return Object.fromEntries(Object.keys(all[0]).map((key) => { const sorted = all.map((s) => s[key]).sort((a, b) => a - b); return [key, { lowest: sorted[0], middle: sorted[runs >> 1], highest: sorted[runs - 1] }]; }));
}
module.exports = { measure };
if (require.main === module) {
  const [file, name, ...rest] = process.argv.slice(2), cut = rest.indexOf('--'), base = settingsOf(cut < 0 ? rest : rest.slice(0, cut)), changes = cut < 0 ? [''] : rest.slice(cut + 1), Model = require(path.resolve(file))[name], { steps = 300, runs = 11, ...settings } = base;
  for (const change of changes) {
    const result = measure((seed) => new Model({ ...settings, ...settingsOf(change.split(',').filter(Boolean)) }, seed), steps, runs);
    console.log(`${change || 'as given'}:  ${Object.entries(result).map(([key, v]) => `${key} ${v.middle.toFixed(3)} (${v.lowest.toFixed(3)} to ${v.highest.toFixed(3)})`).join('   ')}`);
  }
}
