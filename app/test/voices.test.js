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
