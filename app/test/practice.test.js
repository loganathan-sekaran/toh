const test = require('node:test');
const assert = require('node:assert');
const { PRACTICE, buildRound } = require('../practice');
const { CONCEPTS } = require('../concepts');

// A repeatable stream of "random" numbers, different for each seed.
const stream = (seed) => { let a = seed; return () => { a = (a * 1664525 + 1013904223) % 4294967296; return a / 4294967296; }; };

function check(question, lesson) {
  assert.ok(question.ask.endsWith('?'), question.ask);
  assert.ok(question.options.length >= 3 && question.options.length <= 4, question.ask);
  assert.equal(question.options.filter((o) => o.right).length, 1, `${question.ask}: exactly one right answer`);
  assert.equal(new Set(question.options.map((o) => o.text)).size, question.options.length, `${question.ask}: no two choices alike`);
  for (const option of question.options) assert.ok(option.text.length > 0 && option.why.length > 15, `${question.ask}: every choice explains itself`);
  assert.ok(CONCEPTS[lesson].some((k) => k.term === question.idea), `${question.ask}: "${question.idea}" is an idea of this lesson`);
}

test('every lesson with ideas has practice questions, and every question is sound', () => {
  assert.deepEqual(Object.keys(PRACTICE).sort(), Object.keys(CONCEPTS).sort());
  for (const [lesson, bank] of Object.entries(PRACTICE)) {
    assert.ok(bank.length >= 6, lesson);
    for (const item of bank) {
      if (typeof item !== 'function') { check(item, lesson); continue; }
      for (let seed = 1; seed <= 60; seed++) check(item(stream(seed)), lesson); // made-up numbers must always give a sound question
    }
  }
});

test('a round is mixed afresh each time', () => {
  for (const lesson of Object.keys(PRACTICE)) {
    const rounds = [1, 2, 3, 4, 5, 6].map((seed) => buildRound(lesson, stream(seed)));
    for (const round of rounds) {
      assert.equal(round.length, 6);
      assert.equal(new Set(round.map((q) => q.ask)).size, 6, 'no question twice in a round');
    }
    assert.ok(new Set(rounds.map((r) => r.map((q) => q.ask).join('|'))).size > 3, `${lesson}: the order changes`);
    const where = rounds.flatMap((r) => r.map((q) => q.options.findIndex((o) => o.right)));
    assert.ok(new Set(where).size >= 3, `${lesson}: the right answer moves around`);
  }
});
