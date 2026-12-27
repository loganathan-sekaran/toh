const test = require('node:test');
const assert = require('node:assert');
const { partAt, sideways, step, swiped } = require('../core/pages');

test('pages stop at the first and at the last one', () => {
  assert.equal(step(0, 1, 5), 1);
  assert.equal(step(4, 1, 5), 4);
  assert.equal(step(0, -1, 5), 0);
  assert.equal(step(2, -1, 5), 1);
  assert.equal(step(0, 9, 5), 4);
});

test('only a clear move to the side is a swipe', () => {
  assert.equal(sideways(40, 5), true);
  assert.equal(sideways(-40, 5), true);
  assert.equal(sideways(20, 0), false); // too short
  assert.equal(sideways(40, 30), false); // more of a scroll
});

test('a swipe to the left goes on, to the right goes back, a short one stays', () => {
  assert.equal(swiped(-80), 1);
  assert.equal(swiped(80), -1);
  assert.equal(swiped(40), 0);
});

test('the part of a long page that is at the top stays the one named, until the next arrives', () => {
  const tops = [['b', 600], ['a', 0], ['c', 1500]];
  assert.equal(partAt([], 100), null);
  assert.equal(partAt(tops, 0), 'a');
  assert.equal(partAt(tops, 500), 'a'); // the next has not arrived yet
  assert.equal(partAt(tops, 580), 'b'); // it counts a little before it touches the edge
  assert.equal(partAt(tops, 1400), 'b');
  assert.equal(partAt(tops, 1600), 'c');
  assert.equal(partAt(tops, 99999), 'c');
  assert.equal(partAt([['x', 300]], 0), 'x'); // before the first part: the first
});
