// Precision and recall are explained with counts that can be followed, and then held against each other, before anything asks for them.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const { LABS } = require('../labs');
const { wayFor } = require('../path');
const { CLASSES, keyFor } = require('../classes');

const say = (term) => CONCEPTS.outcomes.find((idea) => idea.term === term).say;

test('the pages of precision and recall say where both of their numbers come from', () => {
  assert.match(say('Precision'), /called twelve mails spam, the eight that it found and the four good ones.*eight of twelve/);
  assert.match(say('Recall'), /ten spam mails, the eight that it found and the two that it missed.*eight of ten/);
});

test('a second example holds the two against each other, after both and before the F1 score', () => {
  const terms = CONCEPTS.outcomes.map((idea) => idea.term);
  assert.deepEqual(terms.slice(terms.indexOf('Precision'), terms.indexOf('The F1 score') + 1), ['Precision', 'Recall', 'Two nets', 'The F1 score']);
  assert.match(say('Two nets'), /recall is perfect, ten of ten, but its precision is poor.*precision is perfect, two of two, but its recall is poor/);
  assert.ok(PRACTICE.outcomes.some((item) => item.idea === 'Two nets'));
});

test('a lab that sorts by precision and recall says what they mean', () => {
  for (const [key, lab] of Object.entries(LABS)) for (const task of lab.tasks) {
    if (!(task.bins || []).includes('Precision')) continue;
    for (const word of ['Precision: ', 'Recall: ']) assert.ok((task.facts || []).some((fact) => fact.startsWith(word)), `${key}, ${task.title}: ${word}`);
  }
});

test('in no class does a quiz ask for precision or recall before the lesson that explains them', () => {
  for (const grade of ['none', ...CLASSES]) {
    let known = false;
    for (const { key } of wayFor({ grade }).lessons) {
      const at = keyFor(key, grade);
      if ((CONCEPTS[at] || []).some((idea) => /\bprecision\b/i.test(idea.say) && /^(Precision|Precision and recall)$/.test(idea.term))) known = true;
      if (known) continue;
      for (const item of PRACTICE[at] || []) {
        const q = typeof item === 'function' ? item(Math.random) : item;
        assert.doesNotMatch(`${q.ask} ${q.options.map((o) => o.text).join(' ')}`, /\b(precision|recall)\b/i, `${grade}, ${key}`);
      }
    }
  }
});
