// The order of the lessons, and where the starting test lets a learner begin.
const test = require('node:test');
const assert = require('node:assert/strict');
const { wayFor } = require('../path');
const { CLASSES, DEPTH, NONE, startAt } = require('../classes');

test('the first layer goes from daily life to the data, and the kinds of network come after the first models', () => {
  const keys = wayFor({ grade: NONE, part: 0 }).lessons.map((l) => l.key);
  assert.deepEqual(keys.slice(0, 22), ['basics', 'around', 'rules', 'numbers', 'data', 'cleaning', 'prompts', 'line', 'boundary', 'flowers', 'tree', 'clusters', 'networks', 'phases', 'outcomes', 'thresholds', 'graphs', 'digits', 'squeeze', 'finding', 'transfer', 'faces']);
  for (const grade of [DEPTH, ...CLASSES]) {
    const own = wayFor({ grade, part: 0 }).lessons.map((l) => l.key).filter((key) => key !== 'school');
    assert.deepEqual(own, keys.filter((key) => own.includes(key)), `class ${grade} has another order`);
  }
});

test('whoever begins further on begins with the first lesson of a layer, because the later ones build on it', () => {
  for (const grade of [NONE, DEPTH, ...CLASSES]) for (const part of [1, 2]) {
    const { lessons, start } = wayFor({ grade, part });
    assert.ok(start > 0 && lessons[start].level > lessons[start - 1].level, `class ${grade}, part ${part}: ${lessons[start].key}`);
  }
  const from = (part) => { const way = wayFor({ grade: NONE, part }); return way.lessons[way.start].key; };
  assert.deepEqual([from(0), from(1), from(2)], ['basics', 'line', 'maze']);
  // a way with a single layer has no other place to begin than where its third lies
  assert.equal(startAt(1, [0, 0, 0].map((level) => ({ level }))), 1);
});

test('the name of every lesson fits into two lines beside the counters of the smallest phone', () => {
  const { LESSONS } = require('../path');
  for (const { name } of LESSONS) {
    const lines = name.split(' ').reduce((all, word) => { const last = all[all.length - 1]; return last && `${last} ${word}`.length <= 15 ? [...all.slice(0, -1), `${last} ${word}`] : [...all, word]; }, []);
    assert.ok(lines.length <= 2 && lines.every((l) => l.length <= 16), `${name}: ${lines.join(' / ')}`);
  }
});
