const test = require('node:test');
const assert = require('node:assert');
const { dayText, ideasToRead, kept, missed, opensAt, sound, wasRight } = require('../core/review');
const { buildRound } = require('../practice');

const round = buildRound('basics', () => 0.37), right = (q) => q.options.findIndex((o) => o.right), wrong = (q) => q.options.findIndex((o) => !o.right);

test('a finished quiz is kept as it was asked, with the answers given', () => {
  const answers = round.map((q, i) => (i === 1 || i === 4 ? wrong(q) : right(q)));
  const quiz = kept(round, answers, '2026-12-27');
  assert.equal(quiz.of, round.length);
  assert.equal(quiz.right, round.length - 2);
  assert.deepEqual(missed(quiz), [1, 4]);
  assert.equal(quiz.items[1].ask, round[1].ask);
  assert.deepEqual(quiz.items[1].options.map((o) => o.text), round[1].options.map((o) => o.text)); // in the order they were shown
  assert.equal(quiz.items[1].picked, answers[1]);
  assert.equal(wasRight(quiz.items[0]), true);
  assert.equal(wasRight(quiz.items[1]), false);
  assert.deepEqual(ideasToRead(quiz), [...new Set([round[1].idea, round[4].idea])]);
  assert.equal(sound(quiz), true);
  assert.equal(sound(JSON.parse(JSON.stringify(quiz))), true); // it survives being stored
});

test('a question that was put right on another try is kept as right, with the first answer beside it', () => {
  const first = round.map((q, i) => (i === 1 || i === 4 ? wrong(q) : right(q))), last = first.map((pick, i) => (i === 1 ? right(round[1]) : pick));
  const quiz = kept(round, last, '2026-12-27', first);
  assert.equal(quiz.right, round.length - 1);
  assert.deepEqual(missed(quiz), [4]);
  assert.equal(quiz.items[1].first, first[1]);
  assert.equal(quiz.items[4].first, undefined);
  // the review opens at what is still missed, then at what was missed at first, and else at the beginning
  assert.equal(opensAt(quiz), 4);
  assert.equal(opensAt(kept(round, round.map(right), '2026-12-27', first)), 1);
  assert.equal(opensAt(kept(round, round.map(right), '2026-12-27')), 0);
  assert.equal(sound(quiz), true);
});

test('what cannot be shown is treated as no quiz', () => {
  assert.equal(sound(undefined), false);
  assert.equal(sound({ items: [] }), false);
  assert.equal(sound({ items: [{ ask: 'Why?', options: [{ text: 'a', right: true }], picked: 3 }] }), false);
  assert.equal(sound({ items: [{ ask: 'Why?', options: [{ text: 'a' }], picked: 0 }] }), false);
});

test('the day is written out', () => {
  assert.equal(dayText('2026-12-27'), '27 December 2026');
  assert.equal(dayText('2026-01-05'), '5 January 2026');
  assert.equal(dayText(undefined), '');
});
