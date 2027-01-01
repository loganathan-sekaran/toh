// The lesson about the phases of training says what every phase needs: nothing of the round is left out.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const { labsOf } = require('../labs');
const { wayFor } = require('../path');
const { ageOf } = require('../classes/stages');
const { CLASSES } = require('../classes');

test('the words of a training are all explained: the sets, batch, iteration, epoch, loss, early stopping', () => {
  const all = CONCEPTS.phases.map((idea) => idea.say).join(' ');
  for (const word of ['training set', 'validation set', 'test set', 'batch', 'iteration', 'epoch', 'loss', 'learning rate', 'early stopping', 'baseline']) assert.ok(all.includes(word), word);
  const terms = CONCEPTS.phases.map((idea) => idea.term);
  for (const term of ['How to split', 'What to watch', 'What to correct', 'When to stop', 'The final test', 'Good enough, or another round']) assert.ok(terms.includes(term), term);
});

test('the iterations of an epoch are worked out rightly, whatever the numbers', () => {
  const make = PRACTICE.phases.find((item) => typeof item === 'function');
  for (let k = 0; k < 400; k++) {
    const { ask, options } = make(Math.random), [all, batch] = ask.match(/[\d,]+(?= training)|\d+(?=\. How)/g).map((n) => Number(n.replace(/,/g, '')));
    assert.equal(Number(options.find((o) => o.right).text), all / batch, ask);
    assert.equal(new Set(options.map((o) => o.text)).size, 4, ask);
  }
});

test('it comes after the first models and before the pictures, from the age of 12 on, with labs of its own', () => {
  for (const grade of ['none', ...CLASSES]) {
    const keys = wayFor({ grade }).lessons.map((l) => l.key), at = keys.indexOf('phases');
    if (grade !== 'none' && ageOf(grade) < 12) { assert.equal(at, -1, grade); continue; }
    assert.ok(at > keys.indexOf('data') && at > keys.indexOf('line') && at < keys.indexOf('digits'), grade);
  }
  assert.deepEqual(labsOf('phases').map((lab) => lab.hard === true), [false, false, false, true]);
});

test('learning by heart is always the fault called overfitting, never a step to take', () => {
  const { LABS } = require('../labs');
  const heart = /by heart|memori[sz]/i;
  for (const [key, lab] of Object.entries(LABS)) for (const task of lab.tasks) for (const step of task.steps || []) assert.doesNotMatch(step, heart, `${key}, ${task.title}`);
  // the small trial before the long run is a check of the program, and says so without those words
  const trial = CONCEPTS.phases.find((idea) => idea.term === 'Before the long run');
  assert.doesNotMatch(JSON.stringify(trial), heart);
  assert.match(trial.say, /check of the program, not the real training/);
  const asked = PRACTICE.phases.find((item) => item.idea === 'Before the long run');
  assert.doesNotMatch(JSON.stringify(asked), heart);
  // and the lesson itself gives the fault its name, before the quiz and the labs use it
  assert.match(CONCEPTS.phases.find((idea) => idea.term === 'What to correct').say, /by heart: overfitting/);
});
