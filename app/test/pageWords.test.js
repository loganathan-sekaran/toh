const test = require('node:test');
const assert = require('node:assert/strict');
const { TRY, listWords, meetWords, noteWords, scoreWords, sentences, settingWords, testWords } = require('../core/pageWords');
const { plainly } = require('../core/readAloud');

test('parts become sentences: each has an end, and empty ones are left out', () => {
  assert.equal(sentences('The model', ['It guesses?', null, ''], undefined, 'It  learns.\n'), 'The model. It guesses? It learns.');
});

test('a page about the model: its name, what it says, and its words', () => {
  assert.equal(meetWords({ name: 'Input', say: 'One number goes in.', words: [['weight', 'how much it counts']] }), 'Input. One number goes in. Weight: how much it counts.');
  assert.equal(meetWords({ name: 'Input', say: 'One number goes in.' }), 'Input. One number goes in.');
});

test('scores and settings: each with its value and what it means', () => {
  assert.equal(scoreWords({ after: 'After 3 steps.', verdict: { name: 'Healthy', text: 'It works.' }, measures: [{ name: 'Accuracy', value: '90%', about: 'The share.' }] }), 'How is it doing? After 3 steps. Healthy. It works. Accuracy: 90%. The share.');
  assert.equal(settingWords([{ name: 'Rate', value: 0.1, help: 'How big.' }, { name: 'Model', value: 'Neuron' }]), 'Change how it learns. Rate: 0.1. How big. Model: Neuron.');
});

test('the reasons: the open step, or all the questions', () => {
  const notes = [{ question: 'Why one?', text: ['It is small.'], rows: [['One', 'works']], decision: 'One.' }, { question: 'Why two?', text: ['No.'], decision: 'Two.' }];
  assert.equal(noteWords(notes, 0), 'Why one? It is small. One: works. Decision: One.');
  assert.equal(noteWords(notes, 1), 'Why two? No. Decision: Two.');
  assert.equal(noteWords(notes, -1), 'Why it is built this way. Why one? Why two?');
});

test('a list: each thing with how it stands', () => {
  assert.equal(listWords('Labs', null, [{ name: 'Lab 1', note: 'Not tried yet' }, { name: 'Lab 2' }]), 'Labs. Lab 1. Not tried yet. Lab 2.');
});

test('trying a model: other words before it is trained, and nothing for a lesson without such a page', () => {
  for (const key of Object.keys(TRY)) for (const steps of [0, 12]) assert.match(testWords(key, steps), /^[A-Z].+[.!?]$/);
  assert.notEqual(testWords('mood', 0), testWords('mood', 5));
  assert.equal(testWords('line', 0), null);
});

test('a page that is read only when asked for: its button turns nothing off', () => {
  assert.deepEqual(plainly.press(plainly.state(false)), { read: true });
  assert.deepEqual(plainly.press(plainly.state(true)), { stop: true });
  assert.notEqual(plainly.label('idle'), plainly.label('speaking'));
});
