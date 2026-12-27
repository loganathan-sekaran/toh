const test = require('node:test');
const assert = require('node:assert');
const { CHALLENGE } = require('../challenge');
const { CONCEPTS } = require('../concepts');
const { PRACTICE, buildChallenge, challengeKey, hasChallenge } = require('../practice');

test('every main lesson has a challenge quiz of five sound questions', () => {
  const main = Object.keys(PRACTICE).filter((key) => !key.includes('@'));
  assert.deepEqual(Object.keys(CHALLENGE).sort(), main.sort());
  const asked = new Set(Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function').map((q) => q.ask));
  for (const [lesson, bank] of Object.entries(CHALLENGE)) {
    assert.equal(bank.length, 5, lesson);
    for (const question of bank) {
      assert.ok(question.ask.includes('?'), question.ask);
      assert.equal(question.options.length, 4, question.ask);
      assert.equal(question.options.filter((o) => o.right).length, 1, question.ask);
      assert.equal(new Set(question.options.map((o) => o.text)).size, 4, `${question.ask}: no two choices alike`);
      for (const option of question.options) assert.ok(option.text.length > 0 && option.why.length >= 8, `${question.ask}: every choice explains itself`);
      assert.ok(CONCEPTS[lesson].some((k) => k.term === question.idea), `${question.ask}: "${question.idea}" is an idea of ${lesson}`);
      assert.ok(!asked.has(question.ask), `${question.ask}: not a question of the lesson's own quiz`);
    }
  }
});

test('the length of an answer does not give it away in a challenge quiz either', () => {
  const all = Object.values(CHALLENGE).flat(), size = (o) => o.text.length;
  const longest = all.filter((q) => size(q.options.find((o) => o.right)) > Math.max(...q.options.filter((o) => !o.right).map(size))).length;
  assert.ok(longest / all.length <= 0.3, `the right answer is the longest in ${longest} of ${all.length}`);
});

test('a challenge round has all five questions, mixed, and comes from a place of its own', () => {
  let seed = 3; const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const places = [new Set(), new Set(), new Set(), new Set()], orders = new Set();
  for (let k = 0; k < 200; k++) {
    const round = buildChallenge('line@9', random);
    assert.equal(round.length, 5);
    assert.equal(new Set(round.map((q) => q.ask)).size, 5);
    for (const q of round) { assert.deepEqual(Object.keys(q.from), ['lesson', 'index']); assert.equal(q.from.lesson, 'line!'); places[q.options.findIndex((o) => o.right)].add(q.ask); }
    orders.add(round.map((q) => q.from.index).join(''));
  }
  assert.ok(orders.size > 20, 'the order changes');
  for (const seen of places) assert.equal(seen.size, 5, 'the right answer turns up in every place');
  assert.equal(PRACTICE[challengeKey('line@9')], undefined); // so a missed one is not asked again in the daily mix
  assert.equal(hasChallenge({ easy: false }, 'line@9'), true);
  assert.equal(hasChallenge({ easy: true }, 'line@2'), false); // not for the youngest
  assert.equal(hasChallenge({ easy: false }, 'school@9'), false); // nor for a lesson without one
});
