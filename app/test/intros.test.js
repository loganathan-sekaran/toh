const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { INTROS } = require('../intros');
const { baseOf, gradeOf, isEasy } = require('../classes');
const { sentencesOf } = require('../core/stage');

test('every lesson, in every class, begins with an introduction, and has only that one', () => {
  for (const [key, ideas] of Object.entries(CONCEPTS)) {
    assert.equal(ideas[0].intro, true, key);
    assert.equal(ideas.filter((idea) => idea.intro).length, 1, key);
    const grade = gradeOf(key), own = baseOf(key) === 'school' ? INTROS.school[grade] : INTROS[isEasy(grade) ? 'young' : 'full'][baseOf(key)];
    assert.equal(ideas[0], own, key);
  }
  // and none was written for a lesson that is not there
  for (const lesson of [...Object.keys(INTROS.full), ...Object.keys(INTROS.young)]) assert.ok(CONCEPTS[lesson], lesson);
});

test('an introduction says what the lesson is about, in at least two sentences', () => {
  for (const [lesson, { say }] of Object.entries(INTROS.full)) {
    const n = sentencesOf(say).length;
    assert.ok(n >= 3 && n <= 5, `${lesson}: ${n} sentences`);
    assert.match(say, /this lesson|the next lessons|step by step/i, lesson);
  }
  for (const [lesson, { say }] of [...Object.entries(INTROS.young), ...Object.entries(INTROS.school)]) assert.ok(sentencesOf(say).length >= 2, lesson);
  // the word chatbot is explained where the lessons about chatbots begin
  assert.match(INTROS.full.tokens.say, /A chatbot is a program/);
  assert.match(INTROS.young.tokens.say, /A chatbot is a machine/);
});
