// Writes ../docs/DESIGN_NOTES.md from design-notes.js, so the reasoning can also be read
// on GitHub.   npm run notes
const fs = require('fs');
const path = require('path');
const { DESIGN_NOTES } = require('../design-notes');

const { TRAINED } = require('../lessons');

const TITLES = { hanoi: 'Tower of Hanoi', river: 'River crossing', digits: 'Handwritten digits', ...Object.fromEntries(TRAINED.map((l) => [l.key, l.name])) };
function render() {
  const lines = ['# Why each example is built the way it is', '',
    'Written from `app/design-notes.js` and `app/lessons/` by `npm run notes`. Edit those files, not this one. The same text is shown in the app under "Why it is built this way".',
    'The numbers in the tables come from `app/scripts/measure-hanoi.js`, `measure-river.js`, `measure-digits.js` and `measure-lessons.js`.', ''];
  for (const [key, steps] of Object.entries(DESIGN_NOTES)) {
    lines.push(`## ${TITLES[key]}`, '');
    steps.forEach((step, i) => {
      lines.push(`### ${i + 1}. ${step.question}`, '', ...step.text.flatMap((p) => [p, '']));
      if (step.rows) {
        lines.push('| Setting | Result |', '| --- | --- |');
        for (const [setting, outcome, , chosen] of step.rows) lines.push(`| ${chosen ? `**${setting} (chosen)**` : setting} | ${outcome} |`);
        lines.push('');
      }
      lines.push(`**Decision.** ${step.decision}`, '');
    });
  }
  return lines.join('\n');
}

if (require.main === module) {
  fs.writeFileSync(path.join(__dirname, '..', '..', 'docs', 'DESIGN_NOTES.md'), render());
  console.log('docs/DESIGN_NOTES.md written');
}

module.exports = { render };
