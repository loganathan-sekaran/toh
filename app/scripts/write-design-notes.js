// Writes ../docs/DESIGN_NOTES.md from design-notes.js, so the reasoning can also be read
// on GitHub.   npm run notes
const fs = require('fs');
const path = require('path');
const { DESIGN_NOTES } = require('../design-notes');

const TITLES = { hanoi: 'Tower of Hanoi', river: 'River crossing', digits: 'Handwritten digits' };
const lines = ['# Why each example is built the way it is', '',
  'Written from `app/design-notes.js` by `npm run notes`. Edit that file, not this one. The same text is shown in the app under "Why it is built this way".',
  'The numbers come from `app/scripts/measure-hanoi.js` and `app/scripts/measure-digits.js`.', ''];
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
fs.writeFileSync(path.join(__dirname, '..', '..', 'docs', 'DESIGN_NOTES.md'), lines.join('\n'));
console.log('docs/DESIGN_NOTES.md written');
