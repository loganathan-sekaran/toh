// The contents fit who is learning: nothing plain for those who know it, nothing without words of their own
// for the smallest, and words that are understood everywhere.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { CHALLENGE, PRACTICE, buildMix, buildRound, buildTest, hasMore } = require('../practice');
const { CLASSES, DEPTH, NONE, ageOf, gradeOf, isSmall, questionsIn } = { ...require('../classes'), ...require('../classes/stages') };
const { EASY } = require('../classes/easy');
const { wayFor } = require('../path');

const plainOf = (key) => PRACTICE[key].filter((x) => x.known);
const asked = (key, known) => Array.from({ length: 40 }, () => buildRound(key, undefined, undefined, known)).flat().map((x) => PRACTICE[key][x.from.index]);

test('who knows school maths is not asked plain sums, and who writes software is not asked what Git does', () => {
  const maths = Object.keys(PRACTICE).filter((key) => gradeOf(key) === NONE && plainOf(key).some((x) => x.known === 'maths'));
  assert.deepEqual(maths.sort(), ['attention', 'basics', 'cleaning', 'data', 'digits', 'flowers', 'letters', 'rag', 'squeeze']);
  for (const key of maths) {
    assert.ok(asked(key, []).some((x) => x.known === 'maths'), key);
    assert.ok(asked(key, ['maths']).every((x) => x.known !== 'maths'), key);
  }
  assert.ok(asked('tools', ['software']).every((x) => x.known !== 'software'));
  assert.equal(plainOf('tools').length, 1);
});

test('a quiz stays as long as before for everybody, whatever they know', () => {
  for (const grade of [NONE, DEPTH, ...CLASSES]) for (const knows of [[], ['maths', 'software', 'chatbots']]) {
    const way = wayFor({ grade, knows });
    for (const l of [...way.lessons, ...way.later]) assert.equal(buildRound(way.key(l.key), undefined, undefined, way.known).length, questionsIn(grade), `${grade} ${l.key}`);
  }
  assert.equal(hasMore('letters'), true);
  assert.equal(hasMore('letters', ['maths']), false);
});

test('the starting test and Fine-tuning leave the plain questions out as well', () => {
  const keys = ['basics', 'digits', 'rag', 'letters', 'squeeze'], plain = (x) => PRACTICE[x.from.lesson][x.from.index].known;
  for (let k = 0; k < 60; k++) for (const x of [...buildTest(keys, 5, null, undefined, ['maths']), ...buildMix([], keys, undefined, 6, ['maths'])]) assert.notEqual(plain(x), 'maths');
});

test('from 12 on the own maths lesson replaces "Numbers you need", and from 13 on plain sums are left out', () => {
  for (const grade of CLASSES) {
    const way = wayFor({ grade }), age = ageOf(grade);
    assert.equal(way.lessons.some((l) => l.key === 'numbers'), age === 11, grade);
    assert.deepEqual(way.known, age >= 13 ? ['maths'] : [], grade);
    if (age >= 12) assert.ok(way.later.some((l) => l.key === 'numbers') && way.spare.includes('numbers'));
  }
});

test('every lesson on the way of the smallest has short words of its own', () => {
  for (const grade of CLASSES.filter(isSmall)) for (const l of wayFor({ grade }).lessons) {
    if (l.key !== 'school') assert.ok(EASY[l.key].small, `${grade}: ${l.key}`);
    for (const idea of CONCEPTS[`${l.key}@${grade}`]) assert.ok(idea.say.split(' ').length <= 36, `${l.key}: ${idea.say}`);
  }
});

test('words that only some countries use are left out', () => {
  const texts = [...Object.values(CONCEPTS).flat().flatMap((x) => [x.term, x.say]), ...[...Object.values(PRACTICE), ...Object.values(CHALLENGE)].flat().map((x) => (typeof x === 'function' ? x(() => 0.4) : x)).flatMap((x) => [x.ask, ...x.options.flatMap((o) => [o.text, o.why])])];
  for (const text of texts) assert.doesNotMatch(text, /\bnoughts?\b|\bmum\b|\bpounds?\b|\bhomework\b/i);
});
