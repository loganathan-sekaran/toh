const test = require('node:test');
const assert = require('node:assert/strict');
const { MOST, begun, put, redo, undo, usable } = require('../core/work');

test('what was done can be taken back step by step, and brought back again', () => {
  let w = begun({ a: 0 });
  assert.equal(undo(w), w); // nothing to take back
  assert.equal(redo(w), w);
  w = put(put(put(w, { a: 1 }), { a: 2 }), { a: 3 });
  w = undo(undo(w));
  assert.deepEqual(w.now, { a: 1 });
  w = redo(w);
  assert.deepEqual(w.now, { a: 2 });
  // something new after going back: what was undone is gone
  w = put(w, { a: 9 });
  assert.equal(redo(w), w);
  assert.deepEqual(undo(w).now, { a: 2 });
  assert.deepEqual(undo(undo(undo(w))).now, { a: 0 });
});

test('moving one slider is one step, and doing nothing is none', () => {
  let w = begun({ x: 1, y: 1 });
  assert.equal(put(w, { x: 1, y: 1 }), w);
  w = put(put(put(w, { x: 2, y: 1 }, 'x'), { x: 3, y: 1 }, 'x'), { x: 3, y: 5 }, 'y');
  assert.deepEqual(undo(w).now, { x: 3, y: 1 });
  assert.deepEqual(undo(undo(w)).now, { x: 1, y: 1 });
  // after a step back, the same slider begins a new step
  assert.equal(put(undo(w), { x: 4, y: 1 }, 'x').past.length, 2);
});

test('the way back has an end, and only work that fits the lab is gone on with', () => {
  let w = begun({ n: 0 });
  for (let n = 1; n <= MOST + 10; n++) w = put(w, { n });
  assert.equal(w.past.length, MOST);
  assert.equal(usable(w, { n: 0 }), true);
  assert.equal(usable(w, { other: 0 }), false);
  assert.equal(usable(undefined, { n: 0 }), false);
  assert.equal(usable({ cards: {} }, { n: 0 }), false);
  assert.deepEqual(JSON.parse(JSON.stringify(w)), w); // it can be stored
});
