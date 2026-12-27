const test = require('node:test');
const assert = require('node:assert/strict');
const { countUp, gainOf, saidOf, shortOf } = require('../core/counters');

test('a counter grows by what was added, and not when it falls or is new', () => {
  assert.equal(gainOf(10, 25), 15);
  assert.equal(gainOf(25, 10), 0);
  assert.equal(gainOf(10, 10), 0);
  assert.equal(gainOf(undefined, 10), 0);
  assert.equal(gainOf(10, undefined), 0);
});

test('a counter counts up in a few steps and ends at its new value', () => {
  assert.deepEqual(countUp(0, 3), [1, 2, 3]);
  const far = countUp(100, 180);
  assert.equal(far.length, 8);
  assert.equal(far[far.length - 1], 180);
  assert.ok(far.every((v, i) => v > (i ? far[i - 1] : 100)));
  assert.deepEqual(countUp(5, 5), [5]);
  assert.deepEqual(countUp(9, 4), [4]);
  assert.deepEqual(countUp(0, 10, 2), [5, 10]);
});

test('large numbers are written short', () => {
  assert.equal(shortOf(0), '0');
  assert.equal(shortOf(950), '950');
  assert.equal(shortOf(1000), '1k');
  assert.equal(shortOf(1250), '1.2k');
  assert.equal(shortOf(12345), '12.3k');
  assert.equal(shortOf(123456), '123k');
  assert.equal(shortOf(3400000), '3.4m');
});

test('each counter has words for a screen reader', () => {
  assert.equal(saidOf.streak(0), 'No streak yet');
  assert.equal(saidOf.streak(1), '1 day in a row');
  assert.equal(saidOf.streak(4), '4 days in a row');
  assert.equal(saidOf.points(1), '1 point');
  assert.equal(saidOf.points(120), '120 points');
  assert.equal(saidOf.stars(1), '1 star');
  assert.equal(saidOf.stars(7), '7 stars');
  assert.equal(saidOf.badges(1), '1 badge');
  assert.equal(saidOf.badges(0), '0 badges');
});
