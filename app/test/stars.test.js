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

test('three stars shine most, two shine less, and one star is dull', () => {
  const { shineOf } = require('../core/stars');
  assert.equal(shineOf(0).glow, 0);
  assert.equal(shineOf(1).glow, 0);
  assert.ok(shineOf(1).dull < 1);
  assert.ok(shineOf(2).glow > 0 && shineOf(2).glow < shineOf(3).glow);
  assert.ok(shineOf(2).wide < shineOf(3).wide);
  assert.equal(shineOf(2).dull, 1);
  assert.equal(shineOf(2).moves, false);
  assert.equal(shineOf(3).moves, true);
  assert.deepEqual(shineOf(7), shineOf(0));
  assert.deepEqual(shineOf(undefined), shineOf(0));
});

test('one star asks for the lesson or the quiz again, two stars for one more try, three for nothing', () => {
  const { adviceOf } = require('../core/stars');
  assert.match(adviceOf(1), /Take the lesson again, or try the quiz once more/);
  assert.match(adviceOf(1, true), /Hear the story again, or play once more/);
  assert.match(adviceOf(2), /third star/);
  assert.match(adviceOf(2, true), /third star/);
  assert.equal(adviceOf(3), null);
  assert.equal(adviceOf(0), null);
});

test('a lesson that still owes its lab holds the way like one without its stars', () => {
  const lessons = [{ key: 'a', ready: true }, { key: 'b', ready: false }, { key: 'c' }, { key: 'd' }], full = { right: 6, of: 6 };
  let r = lockedOf(lessons, { a: full, b: full }, 1);
  assert.equal(r.gate.key, 'b');
  assert.deepEqual([...r.locked], ['c', 'd']);
  // what was taken before stays open
  r = lockedOf(lessons, { a: full, b: full, c: full }, 1);
  assert.deepEqual([...r.locked], ['d']);
  // with every lesson open in Settings, nothing is locked
  r = lockedOf(lessons, { a: full, b: full }, 0);
  assert.equal(r.locked.size, 0);
  // once the lab is done, the way goes on
  r = lockedOf(lessons.map((l) => ({ ...l, ready: true })), { a: full, b: full }, 1);
  assert.equal(r.gate.key, 'c');
  assert.equal(r.locked.size, 1);
});

test('testing mode asks for no stars, whatever is chosen', () => {
  const { askedOf } = require('../core/stars');
  assert.equal(askedOf({ stars: 2 }), 2);
  assert.equal(askedOf({ stars: 2, testing: true }), 0);
  assert.equal(askedOf({ testing: false }), 1);
  assert.equal(askedOf(undefined), 1);
});

test('a lesson that an update puts in behind a learner holds up nothing', () => {
  const { lockedOf } = require('../core/stars'), way = ['a', 'new', 'b', 'c', 'd'].map((key) => ({ key })), good = { right: 6, of: 6 }, poor = { right: 1, of: 6 };
  const { locked, gate } = lockedOf(way, { a: good, b: good }, 1);
  assert.equal(gate.key, 'c'); assert.deepEqual([...locked], ['d']);
  // but a quiz that went badly still has to be put right, and whoever begins takes one after the other
  assert.equal(lockedOf(way, { a: poor, b: good }, 1).gate.key, 'a');
  assert.deepEqual([...lockedOf(way, { a: good }, 1).locked], ['b', 'c', 'd']);
  assert.equal(lockedOf([{ key: 'a' }, { key: 'new', ready: false }, { key: 'b' }, { key: 'c' }], { a: good, b: good }, 1).gate.key, 'c');
});
