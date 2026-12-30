// Checks an explanation in pages, such as assets/explanation.json:  node check-explanation.js FILE.json
// Faults: a role without a page, a page that is too short or too long, two pages of one name, a first page that does not define anything.
// It also lists the first place of each word of the trade, so that you can show its meaning on that very page.
const fs = require('fs');

const same = (word) => new RegExp(`\\b${word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(s|es)?\\b`, 'i');
function check({ roles, words = {}, pages }, { least = 60, most = 270 } = {}) {
  const faults = [], first = {};
  for (const role of roles) if (!pages.some((p) => p.role === role)) faults.push(`no page says "${role}". If there is no such thing here, say what takes its place`);
  const order = pages.map((p) => roles.indexOf(p.role));
  if (order.some((n, i) => i && n < order[i - 1])) faults.push('the pages do not follow the order of the roles');
  if (pages[0] && !/\b(is|means)\b/.test(pages[0].say.split(/(?<=[.?!]) /)[0])) faults.push('the first sentence does not say what the thing is');
  pages.forEach((p, i) => {
    if (p.say.length < least || p.say.length > most) faults.push(`"${p.name}" has ${p.say.length} characters, ${least} to ${most} are easy to read`);
    if (pages.findIndex((q) => q.name === p.name) !== i) faults.push(`two pages are called "${p.name}"`);
  });
  for (const word of Object.keys(words)) { const at = pages.findIndex((p) => same(word).test(p.say)); if (at >= 0) (first[pages[at].name] = first[pages[at].name] || []).push(word); }
  return { faults, first };
}
module.exports = { check };

if (require.main === module) {
  const { faults, first } = check(JSON.parse(fs.readFileSync(process.argv[2], 'utf8')));
  for (const [page, list] of Object.entries(first)) console.log(`explain on "${page}": ${list.join(', ')}`);
  for (const fault of faults) console.log(`FAULT ${fault}`);
  console.log(faults.length ? `${faults.length} faults` : 'no faults');
  process.exitCode = faults.length ? 1 : 0;
}
