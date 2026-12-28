const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { LOOK, pressed, stateOf } = require('../core/readAloud');

test('the button has three states: silent, speaking, and off for all questions', () => {
  assert.equal(stateOf({ on: true, reading: false }), 'idle');
  assert.equal(stateOf({ on: true, reading: true }), 'speaking');
  assert.equal(stateOf({ on: false, reading: false }), 'off');
  assert.equal(stateOf({ on: false, reading: true }), 'speaking'); // asked for once, while it is off
});

test('a press reads, stops for all questions, or turns it on again', () => {
  assert.deepEqual(pressed('idle'), { read: true });
  assert.deepEqual(pressed('speaking'), { stop: true, set: false });
  assert.deepEqual(pressed('off'), { read: true, set: true });
});

test('each state has its own picture, and words for a screen reader', () => {
  const pictures = fs.readFileSync(path.join(__dirname, '..', 'Mascot.js'), 'utf8');
  assert.equal(new Set(Object.values(LOOK).map((look) => look.icon)).size, 3);
  for (const look of Object.values(LOOK)) { assert.ok(pictures.includes(`${look.icon}: require(`), look.icon); assert.ok(look.label.length > 5); assert.equal(look.word, undefined); } // the picture alone says it
});
