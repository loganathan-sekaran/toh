// Prepares multiple-choice questions for a review:  node review-quiz.js FILE.json [more.json ...] [--sheet=OUT.txt] [--most=20]
// A file holds { ideas: [{ term, say }], quiz: [{ idea, ask, options: [{ text, right, why }] }] }, as in assets/quiz.json.
//   GAP      the page behind a question shares hardly a word with it. Perhaps it does not explain what is asked
//   DOUBT    a wrong choice that may be true after all: its own reason admits something, or it is a verdict and not a fact
//   the sheet  every question with all its choices, short enough to be read in one go. Only reading finds the rest
// A script cannot know what is true. It says where to look first.
const fs = require('fs');

const LITTLE = new Set('a an and are as at be been but by can could did do does each every for from get gets had has have he her him his how if in into is it its just like made make makes many may more most much no nor not of on one only or other our out over she should so some such than that the their them then there these they this those to two up very was we were what when where which who why will with would you your'.split(' '));
const stem = (word) => word.replace(/(ing|ies|ed|es|s|ly|er|est)$/, '').replace(/(.)\1$/, '$1');
const words = (text) => [...new Set((text.toLowerCase().match(/\p{L}{3,}/gu) || []).filter((w) => !LITTLE.has(w)).map(stem))];

// What in the reason of a wrong choice gives way to the learner who chose it.
const ADMITS = [/^(true|right|correct|yes)\b[,.]? ?(but)?/i, /\b(is|may be|can be) (true|right|so)\b[^.]*\bbut\b/i, /\bthat can happen\b/i, /\b(helps?|counts?|matters?|plays) a (little|part)\b/i, /\bnot the (only|main|whole) (reason|one)\b/i, /\bthe main reason\b/i, /\b(sometimes|partly|to some extent|for some)\b/i];
// A judgement that two people can see differently, where the question asks what a result means.
const VERDICT = /\b(good|bad|broken|great|excellent|poor|useless|wrong|perfect|fine|finished)\b/i, MEANS = /\b(what (have you got|does (that|this|it) (tell|show|mean|say)|follows|is it|do you (know|say|conclude))|how good)\b/i;

function review({ ideas = [], quiz = [] }, { enough = 0.25 } = {}) {
  const gaps = [], doubts = [];
  for (const { idea, ask, options } of quiz) {
    const page = ideas.find((i) => i.term === idea), right = options.find((o) => o.right);
    if (!page) gaps.push({ ask, idea, share: 0, missing: [] });
    else {
      const there = new Set(words(`${page.term} ${page.say}`)), needed = words(`${ask} ${right ? right.text : ''}`), missing = needed.filter((w) => !there.has(w)), share = 1 - missing.length / Math.max(3, needed.length);
      if (share < enough) gaps.push({ ask, idea, share, missing });
    }
    for (const o of options.filter((one) => !one.right)) {
      if (ADMITS.some((sign) => sign.test(o.why || ''))) doubts.push({ ask, text: o.text, why: o.why, reason: 'its reason admits something' });
      else if (MEANS.test(ask) && VERDICT.test(o.text)) doubts.push({ ask, text: o.text, why: o.why, reason: 'a verdict, not a fact' });
    }
  }
  return { gaps: gaps.sort((a, b) => a.share - b.share), doubts };
}
// All questions in a form that is quick to read: the right choice with +, the others with their reasons.
const sheet = ({ title = '', quiz = [] }) => quiz.map(({ idea, ask, options }) => `${title ? `${title}, ` : ''}${idea} | ${ask}\n${[...options].sort((a, b) => Number(!!b.right) - Number(!!a.right)).map((o) => ` ${o.right ? '+' : '-'} ${o.text}${o.right || !o.why ? '' : `  [${o.why}]`}`).join('\n')}`).join('\n\n');

// Questions that a function makes: tries it with many draws, and says when what is claimed does not hold for one of them.
//   everyDraw((random) => question, (question) => true or what is wrong)
function everyDraw(make, holds, draws = 300) {
  const wrong = [];
  for (let k = 0; k < draws; k++) { let s = (k + 1) * 9301; const random = () => { s = (s * 9301 + 49297) % 233280; return s / 233280; }, question = make(random), said = holds(question); if (said !== true) wrong.push({ ask: question.ask, said }); }
  return wrong;
}

module.exports = { everyDraw, review, sheet };
if (require.main === module) {
  const files = process.argv.slice(2).filter((a) => !a.startsWith('--')), option = (name, other) => { const found = process.argv.find((a) => a.startsWith(`--${name}=`)); return found ? found.slice(name.length + 3) : other; }, out = option('sheet', ''), most = Number(option('most', 20)), pages = [], all = [];
  let n = 0;
  for (const file of files) {
    const lesson = JSON.parse(fs.readFileSync(file, 'utf8')), { gaps, doubts } = review(lesson); n += (lesson.quiz || []).length;
    all.push(...gaps.map((g) => ({ ...g, file })));
    for (const d of doubts) console.log(`DOUBT  ${file}: "${d.ask}"\n       ${d.text}  [${d.why}]  ${d.reason}`);
    pages.push(sheet(lesson));
  }
  // the emptiest first: short questions share few words with any page, so the list is only as good as its top
  for (const g of all.sort((a, b) => a.share - b.share).slice(0, most)) console.log(`GAP    ${g.file}: "${g.ask}"\n       "${g.idea}" does not speak of: ${g.missing.join(', ') || 'anything, there is no such page'}`);
  if (out) fs.writeFileSync(out, `${pages.join('\n\n')}\n`);
  console.log(`${n} questions${out ? `, all of them to read in ${out}` : '. Add --sheet=FILE to get them all to read'}`);
}
