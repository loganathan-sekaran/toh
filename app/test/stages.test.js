// Who is learning: the stage of life, the age, and what a grown-up knows already.
const test = require('node:test');
const assert = require('node:assert/strict');
const { KNOWN, STAGES, ageOf, gradeFor, isGrown, needless, stageOf } = require('../classes/stages');
const { CLASSES, DEPTH, NONE, nameOf } = require('../classes');
const { LESSONS, certifiable, wayFor } = require('../path');

test('every age from 3 to 18 has its texts, and no age is asked for twice', () => {
  const ages = STAGES.flatMap((s) => s.ages || []);
  assert.deepEqual(ages, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]);
  assert.deepEqual([...new Set(ages.map(gradeFor))], CLASSES);
  assert.equal(gradeFor(3), 'kg');
  for (const grade of CLASSES) assert.equal(gradeFor(ageOf(grade)), grade);
});

test('nothing speaks of a class, a grade or a kind of school that only some countries have', () => {
  const words = [...STAGES, ...KNOWN].flatMap((x) => [x.name, x.about]).concat(CLASSES.map(nameOf), CLASSES.map((grade) => wayFor({ grade }).lessons[0].kind || ''));
  for (const text of words) assert.doesNotMatch(text, /\bKG\b|kindergarten|\bclass\b|\bgrade|standard|high school|\bjunior|sixth form/i);
  assert.equal(nameOf('7'), 'Age 12');
});

test('the stage of a learner: as chosen, by the age for a child of before, and otherwise it has to be asked', () => {
  assert.equal(stageOf({ stage: 'college', grade: NONE }), 'college');
  assert.deepEqual(['kg', '1', '6', '7', '12'].map((grade) => stageOf({ grade })), ['small', 'primary', 'primary', 'secondary', 'secondary']);
  for (const grade of [NONE, DEPTH, null, undefined]) assert.equal(stageOf({ stage: null, grade }), null);
  assert.deepEqual(STAGES.filter((s) => isGrown(s.key)).map((s) => s.key), ['college', 'work']);
});

test('what a grown-up knows leaves the way and waits as an extra, and a child keeps every lesson of its age', () => {
  const keys = (list) => list.map((l) => l.key), all = LESSONS.length;
  for (const k of KNOWN) for (const lesson of k.lessons) assert.ok(LESSONS.some((l) => l.key === lesson), lesson);
  const way = wayFor({ grade: NONE, part: 0, knows: ['maths', 'software'] });
  assert.deepEqual(keys(way.later), ['rules', 'numbers']);
  assert.equal(way.lessons.length, all - 2);
  assert.ok(!keys(way.lessons).includes('numbers'));
  assert.ok(certifiable(way)[0].every((l) => l.key !== 'numbers')); // no certificate waits for it
  assert.deepEqual(keys(wayFor({ grade: DEPTH, knows: ['chatbots'] }).later), ['prompts']);
  assert.equal(wayFor({ grade: NONE }).later.length, 0);
  assert.deepEqual(needless(undefined), []);
  assert.deepEqual(keys(wayFor({ grade: '9', knows: ['maths'] }).lessons), keys(wayFor({ grade: '9' }).lessons));
  // the first lesson stays, whatever is known, and the starting points still lie at the start of a layer
  const most = { grade: NONE, knows: KNOWN.map((k) => k.key) };
  assert.equal(wayFor({ ...most, part: 0 }).lessons[0].key, 'basics');
  for (const part of [1, 2]) { const { lessons, start } = wayFor({ ...most, part }); assert.notEqual(lessons[start].level, lessons[start - 1].level); }
});
