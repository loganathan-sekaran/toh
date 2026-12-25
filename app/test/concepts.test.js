const test = require('node:test');
const assert = require('node:assert');
const { CONCEPTS } = require('../concepts');

test('every lesson introduces its ideas, each with words to say, a picture, and where to see it', () => {
  assert.deepEqual(Object.keys(CONCEPTS).sort(), ['digits', 'hanoi', 'river']);
  for (const [lesson, concepts] of Object.entries(CONCEPTS)) {
    assert.ok(concepts.length >= 4, lesson);
    assert.equal(new Set(concepts.map((k) => k.term)).size, concepts.length, `${lesson}: no idea twice`);
    for (const k of concepts) {
      assert.ok(k.term.length > 3 && k.see.length > 10, k.term);
      // spoken aloud: whole sentences, no symbols a voice would stumble over, not too long
      assert.ok(k.say.length > 60 && k.say.length < 330 && /[.]$/.test(k.say), `${k.term}: ${k.say.length} characters`);
      assert.ok(!/[%()\[\]{}<>=*_#]|\d+x\d+/.test(k.say), `${k.term}: plain words only`);
      const p = k.picture;
      assert.ok(['flow', 'bars', 'grid', 'cards'].includes(p.kind) && p.note, k.term);
      if (p.kind === 'flow') assert.ok(p.boxes.length >= 3 && p.boxes.length <= 5, k.term);
      if (p.kind === 'bars') assert.ok(p.labels.length === p.from.length && p.labels.length === p.to.length && [...p.from, ...p.to].every((v) => v >= 0 && v <= 1), k.term);
      if (p.kind === 'grid') assert.ok(['pixels', 'window', 'blocks', 'nudge'].includes(p.mode), k.term);
      if (p.kind === 'cards') assert.ok(p.count > 0 && p.count <= 16, k.term);
    }
  }
});
