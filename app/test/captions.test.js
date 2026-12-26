const test = require('node:test');
const assert = require('node:assert');
const { COLOURS, USUAL, captionLook } = require('../core/captions');
const { contrast } = require('../core/themes');

test('captions are half see-through to begin with, and take what is chosen', () => {
  const usual = captionLook(undefined, '#ffc93c');
  assert.equal(usual.box, 'rgba(9, 22, 26, 0.5)');
  assert.equal(usual.word.backgroundColor, '#ffc93c');
  assert.equal(usual.sentence, null);
  const own = captionLook({ back: '#ffffff', clear: 0, ink: '#09161a', sentence: '#8fc7ff', word: 'none' }, '#ffc93c');
  assert.equal(own.box, 'rgba(255, 255, 255, 1)');
  assert.deepEqual([own.word, own.sentence.backgroundColor, own.edge], [null, '#8fc7ff', 'rgba(255, 255, 255, 0.85)']);
});

test('text on every highlight can be read, and broken values fall back', () => {
  for (const [colour] of COLOURS) { const { word } = captionLook({ word: colour }, '#ffc93c'); assert.ok(contrast(word.color, word.backgroundColor) >= 4.5, colour); }
  const odd = captionLook({ ink: 'x', clear: 'y', back: null, word: 7 }, '#ffc93c');
  assert.deepEqual([odd.ink, odd.clear, odd.word], [USUAL.ink, USUAL.clear, null]);
  assert.equal(captionLook({ clear: 400 }, '#ffc93c').clear, 100);
});
