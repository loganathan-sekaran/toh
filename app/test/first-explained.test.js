// A quiz or a lab asks for a word only after a lesson has explained it: in the same lesson, or in one before it on the way.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const { labsOf } = require('../labs');
const { wayFor } = require('../path');

const WORDS = ['batch', 'iteration', 'epoch', 'learning rate', 'loss', 'validation', 'early stopping', 'baseline', 'overfit', 'underfit', 'supervised', 'unsupervised', 'reinforcement', 'hyperparameter', 'backpropagation', 'softmax', 'precision', 'recall', 'confusion matrix', 'embedding', 'token', 'pooling'];
const textOf = (o) => (typeof o === 'string' ? o : o && typeof o === 'object' ? Object.values(o).map(textOf).join(' ') : '');

test('no quiz and no lab asks for a word of training that no lesson has explained yet', () => {
  const known = new Set();
  for (const { key } of wayFor({ grade: 'none' }).lessons) {
    const ideas = (CONCEPTS[key] || []).map((idea) => `${idea.term}. ${idea.say}`).join(' ');
    for (const word of WORDS) if (new RegExp(`\\b${word}`, 'i').test(ideas)) known.add(word);
    const quiz = (PRACTICE[key] || []).map((item) => (typeof item === 'function' ? item(Math.random) : item)).map((q) => textOf([q.ask, q.options.map((o) => o.text)])).join(' ');
    // what a lab explains itself, in its facts, may be asked there
    const labs = labsOf(key).map((lab) => { const facts = (lab.facts || []).join(' ').toLowerCase(); return [textOf([lab.ask, lab.bins, lab.steps, (lab.cards || []).map((card) => card.text)]), facts]; });
    for (const word of WORDS) {
      if (known.has(word)) continue;
      const find = new RegExp(`\\b${word}`, 'i');
      assert.doesNotMatch(quiz, find, `the quiz of ${key} asks for "${word}"`);
      for (const [asked, facts] of labs) assert.ok(!find.test(asked) || facts.includes(word), `a lab of ${key} asks for "${word}"`);
    }
  }
});

test('batch, iteration and epoch each have an idea of their own, with the same thousand photos as the example', () => {
  const say = (term) => CONCEPTS.phases.find((idea) => idea.term === term).say;
  assert.match(say('Batch'), /thousand photos.*hundred photos.*batch.*ten batches/);
  assert.match(say('Iteration'), /one iteration.*first hundred photos.*ten iterations/);
  assert.match(say('Epoch'), /one epoch.*ten iterations.*five epochs.*fifty/);
  const terms = CONCEPTS.phases.map((idea) => idea.term);
  assert.deepEqual(terms.filter((term) => ['Batch', 'Iteration', 'Epoch', 'Inside one iteration'].includes(term)), ['Batch', 'Iteration', 'Epoch', 'Inside one iteration']);
  for (const term of ['Batch', 'Iteration', 'Epoch']) assert.ok(PRACTICE.phases.some((item) => (typeof item === 'function' ? item(Math.random) : item).idea === term), `a question about ${term}`);
});
