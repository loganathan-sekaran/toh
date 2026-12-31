const test = require('node:test');
const assert = require('node:assert/strict');
const { retakeOf } = require('../core/retake');

test('what comes back after a miss says what it is, and that it still counts', () => {
  assert.deepEqual(retakeOf('question'), { title: 'You missed this question before. Here it is again.', note: 'Get it right now, and it counts in full.' });
  assert.equal(retakeOf('card').title, 'You missed this card before. Here it is again.');
  assert.deepEqual(retakeOf('question', { easy: true }), { title: 'You missed this one before. Here it is again!', note: 'Try it once more. It still counts!' });
});

test('pairs are counted, and those that were right stay joined', () => {
  assert.equal(retakeOf('pairs', { many: 1 }).title, 'You missed one pair. Here it is again.');
  assert.deepEqual(retakeOf('pairs', { many: 3 }), { title: 'You missed 3 pairs. Here they are again.', note: 'The pairs you got right stay joined.' });
});
