const test = require('node:test');
const assert = require('node:assert');
const { enough, lockedOf, needOf, starsOf, starsText } = require('../core/stars');

test('stars follow the share of right answers', () => {
  const of6 = [0, 1, 2, 3, 4, 5, 6].map((right) => starsOf({ right, of: 6 }));
  assert.deepEqual(of6, [0, 0, 0, 1, 1, 2, 3]); // a third is not more than a third, two thirds not more than two thirds
  assert.deepEqual([0, 1, 2, 3, 4, 5].map((right) => starsOf({ right, of: 5 })), [0, 0, 1, 1, 2, 3]);
  assert.deepEqual([0, 1, 2, 3].map((right) => starsOf({ right, of: 3 })), [0, 0, 1, 3]);
  assert.equal(starsOf(undefined), 0);
  assert.equal(starsOf({ right: 0, of: 0 }), 0);
  assert.equal(starsText(2), '2 of 3 stars');
});

test('one star is needed unless Settings ask for more', () => {
  assert.equal(needOf(undefined), 1);
  assert.equal(needOf(null), 1);
  assert.equal(needOf(2), 2);
  assert.equal(needOf(3), 3);
  assert.equal(needOf(7), 1);
  assert.equal(needOf(0), 0); // every lesson open
  assert.equal(enough({ right: 0, of: 6 }, 0), true);
  assert.equal(enough(undefined, 0), false); // the quiz must have been taken
  assert.equal(enough({ right: 3, of: 6 }, 1), true);
  assert.equal(enough({ right: 3, of: 6 }, 2), false);
  assert.equal(enough({ right: 5, of: 6 }, 2), true);
  assert.equal(enough({ right: 5, of: 6 }, 3), false);
  assert.equal(enough(undefined, 1), false);
});

test('what comes after the first lesson without enough stars is locked', () => {
  const lessons = ['a', 'b', 'c', 'd', 'e'].map((key) => ({ key }));
  const keys = (r) => [...r.locked].join('');
  // nothing taken yet: the first is the one to work on
  let r = lockedOf(lessons, {}, 1);
  assert.equal(r.gate.key, 'a');
  assert.equal(keys(r), 'bcde');
  // one star on the first opens the second, and no further
  r = lockedOf(lessons, { a: { right: 3, of: 6 } }, 1);
  assert.equal(r.gate.key, 'b');
  assert.equal(keys(r), 'cde');
  // the same score is not enough when two stars are asked for
  r = lockedOf(lessons, { a: { right: 3, of: 6 } }, 2);
  assert.equal(r.gate.key, 'a');
  assert.equal(keys(r), 'bcde');
  // a quiz without a star does not open the next lesson
  r = lockedOf(lessons, { a: { right: 6, of: 6 }, b: { right: 1, of: 6 } }, 1);
  assert.equal(r.gate.key, 'b');
  assert.equal(keys(r), 'cde');
  // what was taken before stays open, whatever the rule is now
  r = lockedOf(lessons, { a: { right: 3, of: 6 }, d: { right: 2, of: 6 } }, 3);
  assert.equal(r.gate.key, 'a');
  assert.equal(keys(r), 'bce');
  // a way that begins later leaves what is before it free
  r = lockedOf(lessons, {}, 1, 2);
  assert.equal(r.gate.key, 'c');
  assert.equal(keys(r), 'de');
  // with every lesson open nothing is locked, and the first one without a quiz is the one to go on with
  r = lockedOf(lessons, { a: { right: 1, of: 6 } }, 0);
  assert.equal(r.gate.key, 'b');
  assert.equal(r.locked.size, 0);
  // everything has its stars
  r = lockedOf(lessons, Object.fromEntries(lessons.map((l) => [l.key, { right: 6, of: 6 }])), 3);
  assert.equal(r.gate, null);
  assert.equal(r.locked.size, 0);
});
