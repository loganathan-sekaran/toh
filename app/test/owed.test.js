const test = require('node:test');
const assert = require('node:assert/strict');
const { owedOf, wasTrained } = require('../core/owed');
const { EMPTY, POINTS, award } = require('../core/journey');
const { LESSONS, PLAIN, nextOpen, trains, wayFor } = require('../path');

const good = { right: 6, of: 6 };

test('a lesson asks for its training first, then for a lab, then for nothing', () => {
  assert.equal(owedOf({ trains: true }), 'train');
  assert.equal(owedOf({ trains: true, trained: true }), null);
  assert.equal(owedOf({ labs: ['a:0'] }), 'lab');
  assert.equal(owedOf({ labs: ['a:0'], best: { 'a:0': good } }), null);
  assert.equal(owedOf({}), null);
});

test('a training that was finished once is known for good, also on later days', () => {
  assert.equal(wasTrained(EMPTY, 'line'), false);
  assert.equal(wasTrained(undefined, 'line'), false);
  let journey = award(EMPTY, POINTS.training, '2026-12-01', 'line');
  journey = award(journey, POINTS.idea, '2026-12-05', 'idea-maze-0');
  assert.equal(wasTrained(journey, 'line'), true);
  assert.equal(wasTrained(journey, 'maze'), false);
});

test('every lesson is either plain or has a model to train', () => {
  for (const lesson of LESSONS) assert.equal(trains(lesson.key), !PLAIN[lesson.key], lesson.key);
  for (const key of ['line', 'digits', 'river', 'hanoi', 'agent']) assert.equal(trains(key), true, key);
  assert.equal(trains('school'), false);
});

test('the button to the next lesson never leads past a lesson that holds up the way', () => {
  const way = wayFor({ grade: 'none', part: 0 }), keys = way.lessons.map((l) => l.key), owed = (key) => (key === keys[1] ? 'train' : null);
  const progress = Object.fromEntries(keys.slice(0, 3).map((key) => [way.key(key), good]));
  assert.equal(nextOpen(way, keys[2], progress, 1, () => null).key, keys[3]);
  assert.equal(nextOpen(way, keys[2], progress, 1, owed).key, keys[1], 'the one that was not trained comes first');
  assert.equal(nextOpen(way, keys[2], progress, 0, owed).key, keys[3], 'where every lesson is open, it just goes on');
});
