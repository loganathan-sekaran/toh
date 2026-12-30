// Checks lessons for what a script can see:  node check-lesson.js lesson.json [more.json ...]
const fs = require('fs');

const sentences = (text) => text.match(/\S.*?(?:[.!?]+["']?(?=\s|$)|$)/gs) || [];
const count = (text) => text.split(/\s+/).filter(Boolean).length;
// What fits an age: words in a sentence, characters in an idea, letters in a word.
const limitsFor = (age) => (age <= 7 ? { words: 16, say: 150, letters: 9 } : age <= 11 ? { words: 24, say: 235, letters: 11 } : { words: 40, say: 330, letters: 15 });

function check(lesson) {
  const faults = [], notes = [], limits = limitsFor(lesson.ages ? lesson.ages[0] : 99), { ideas = [], quiz = [] } = lesson, terms = ideas.map((i) => i.term);
  const spoken = [['intro', lesson.intro || ''], ...ideas.map((i) => [i.term, i.say])];
  for (const [where, text] of spoken) {
    if (text.length < 60 || (where !== 'intro' && text.length > limits.say)) faults.push(`${where}: ${text.length} characters, 60 to ${limits.say} are good`);
    if (!/[.!?]$/.test(text)) faults.push(`${where}: does not end as a sentence`);
    if (/[()[\]{}<>=*_#%/]|\u2013|\u2014/.test(text)) faults.push(`${where}: a sign that a voice stumbles over: ${text.match(/\S*[()[\]{}<>=*_#%/\u2013\u2014]\S*/)[0]}`);
    for (const s of sentences(text)) if (count(s) > limits.words) faults.push(`${where}: a sentence of ${count(s)} words: "${s.slice(0, 60)}..."`);
    const long = [...new Set(text.match(/[\p{L}]+/gu) || [])].filter((w) => w.length > limits.letters);
    if (long.length) notes.push(`${where}: long words: ${long.join(', ')}`);
  }
  if (new Set(terms).size !== terms.length) faults.push('two ideas have the same name');
  for (const term of terms) if (!quiz.some((q) => q.idea === term)) faults.push(`no question about "${term}"`);
  let longest = 0, shortest = 0;
  for (const q of quiz) {
    const right = q.options.filter((o) => o.right), wrong = q.options.filter((o) => !o.right), size = (o) => o.text.length;
    if (!terms.includes(q.idea)) faults.push(`${q.ask}: "${q.idea}" is no idea of this lesson`);
    if (right.length !== 1 || wrong.length !== 3) { faults.push(`${q.ask}: ${right.length} right and ${wrong.length} wrong choices`); continue; }
    if (new Set(q.options.map((o) => o.text)).size < 4) faults.push(`${q.ask}: two choices are alike`);
    for (const o of q.options) if (!o.why || o.why.length < 8) faults.push(`${q.ask}: "${o.text}" does not say why`);
    if (/\b(all|none|both) of (these|the above)\b/i.test(q.options.map((o) => o.text).join(' '))) faults.push(`${q.ask}: a choice about the other choices`);
    if (size(right[0]) > Math.max(...wrong.map(size))) longest++;
    if (size(right[0]) < Math.min(...wrong.map(size))) shortest++;
  }
  // by chance each happens in one of four questions
  if (quiz.length >= 6) for (const [n, what] of [[longest, 'longest'], [shortest, 'shortest']]) if (n / quiz.length > 0.4) faults.push(`the right answer is the ${what} in ${n} of ${quiz.length} questions`);
  return { faults, notes };
}

module.exports = { check };
if (require.main === module) {
  let bad = 0;
  for (const file of process.argv.slice(2)) {
    const { faults, notes } = check(JSON.parse(fs.readFileSync(file, 'utf8')));
    console.log(`${file}: ${faults.length ? `${faults.length} faults` : 'no faults'}`);
    for (const f of faults) console.log(`  ✕ ${f}`);
    for (const n of notes) console.log(`  · ${n}`);
    bad += faults.length;
  }
  process.exit(bad ? 1 : 0);
}
