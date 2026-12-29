const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs'), path = require('path');
const { MOVES, between, resultSound } = require('../core/transitions');
const { SMALL, loudness } = require('../core/loudness');

test('every move is short, begins somewhere else than it ends, and has a sound that exists', () => {
  for (const [name, move] of Object.entries(MOVES)) {
    assert.ok(move.ms >= 200 && move.ms <= 450, name);
    assert.ok(move.x !== 0 || move.y !== 0 || move.scale !== 1, name);
    assert.ok(Math.abs(move.x) <= 0.6 && move.scale > 0.5 && move.scale <= 1, name);
    if (move.sound === null) { assert.equal(name, 'reveal'); continue; } // a result has a tune of its own
    assert.ok(fs.existsSync(path.join(__dirname, '..', 'assets', 'sounds', `${move.sound}.mp3`)), move.sound);
    // heard often, so it stays in the background, more so while he speaks, and not at all when sounds are off
    assert.ok(SMALL.includes(move.sound), move.sound);
    assert.ok(loudness('soft', move.sound, true) < 0.1);
    assert.equal(loudness('off', move.sound, false), 0);
  }
});

test('the direction of a move says where one goes', () => {
  assert.equal(between(0, 2), 'forward');
  assert.equal(between(2, 1), 'backward');
  assert.equal(between(1, 1), null);
  // what lies ahead comes from the right, and what one goes back to from the left
  assert.ok(MOVES.forward.x > 0 && MOVES.open.x > 0 && MOVES.turn.x > 0);
  assert.ok(MOVES.backward.x < 0 && MOVES.close.x < 0 && MOVES.unturn.x < 0 && MOVES.retry.x < 0);
  assert.deepEqual([resultSound(true, true), resultSound(false, true), resultSound(false, false)], ['perfect', 'pass', 'again']);
});
