const test = require('node:test');
const assert = require('node:assert');
const { listVoices, RATES } = require('../core/voices');

test('phone voice codes become readable names, English only, without repeats', () => {
  const v = (identifier, language, name = identifier, more = {}) => ({ identifier, language, name, ...more });
  const list = listVoices([
    v('en-us-x-sfg-network', 'en-US'), v('en-us-x-sfg-local', 'en-US'), v('en-in-x-ena-local', 'en-IN'), v('en-in-x-ena-local', 'en-IN'),
    v('ta-in-x-tac-local', 'ta-IN'), v('com.apple.Samantha', 'en-US', 'Samantha'), v('google-uk', 'en_GB', 'Google UK English Female', { localService: false }), v('x', undefined), null,
  ]);
  assert.deepEqual(list.map((x) => x.id).sort(), ['com.apple.Samantha', 'en-in-x-ena-local', 'en-us-x-sfg-local', 'en-us-x-sfg-network', 'google-uk']);
  assert.equal(new Set(list.map((x) => x.name)).size, list.length);
  const by = Object.fromEntries(list.map((x) => [x.id, x]));
  assert.equal(by['en-in-x-ena-local'].name, 'Indian English 1');
  assert.equal(by['com.apple.Samantha'].name, 'Samantha');
  assert.ok(by['en-us-x-sfg-network'].about.includes('needs internet') && by['google-uk'].about.includes('needs internet'));
  assert.equal(by['en-us-x-sfg-local'].about, 'works offline');
  assert.deepEqual(listVoices([]), []);
  assert.ok(RATES.slower < RATES.normal && RATES.normal < RATES.faster);
});

test('after a pause the reading goes on at the start of the word it was in', () => {
  const { wordAt } = require('../core/voices');
  const text = 'A model learns from examples.';
  assert.equal(wordAt(text, 0), 0);
  assert.equal(text.slice(wordAt(text, 10)), 'learns from examples.', 'inside a word');
  assert.equal(text.slice(wordAt(text, 8)), 'learns from examples.', 'at its first letter');
  assert.equal(text.slice(wordAt(text, 7.9)), 'model learns from examples.');
  assert.equal(text.slice(wordAt(text, 27)), 'examples.', 'the last word is still said');
  assert.equal(wordAt(`${text} `, 999), 0, 'nothing left: from the beginning');
  assert.equal(wordAt(text, -5), 0);
});
