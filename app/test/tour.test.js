const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { STEPS, after, due } = require('../core/tour');

test('every page of the tour has a title, a short text and pictures that the app has', () => {
  const pictures = fs.readFileSync(path.join(__dirname, '..', 'Mascot.js'), 'utf8');
  assert.ok(STEPS.length >= 6 && STEPS.length <= 10);
  assert.equal(new Set(STEPS.map((s) => s.key)).size, STEPS.length);
  for (const step of STEPS) {
    assert.ok(step.title.length > 3 && step.title.length <= 34, step.title);
    assert.ok(step.text.length > 40 && step.text.length <= 240, `${step.key}: ${step.text.length}`);
    assert.ok(step.pico || (step.icons.length >= 2 && step.icons.length <= 4));
    for (const name of step.icons || []) assert.ok(new RegExp(`\\b${name}: require\\(|emblem`).test(pictures) && (name.startsWith('emblem') || pictures.includes(`${name}: require(`)), name);
  }
});

test('the tour tells of the main things: lessons, quiz, counters, sound and settings', () => {
  const all = STEPS.map((s) => `${s.title} ${s.text}`).join(' ');
  for (const word of ['Network', 'quiz', 'stars', 'deep dive', 'points', 'badges', 'Fine-tuning', 'mutes', 'Captions', 'Settings', 'Google', 'skip']) assert.ok(all.includes(word), word);
});

test('Next and Back move through the pages, and Next on the last one ends the tour', () => {
  assert.equal(after(0, 1), 1);
  assert.equal(after(3, -1), 2);
  assert.equal(after(0, -1), 0);
  assert.equal(after(STEPS.length - 1, 1), null);
});

test('the tour comes once for each learner, when the home screen is free', () => {
  assert.equal(due({ toured: false }, true), true);
  assert.equal(due({}, true), true);
  assert.equal(due({ toured: true }, true), false);
  assert.equal(due({ toured: false }, false), false);
  assert.equal(due(null, true), false);
});
