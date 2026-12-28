const test = require('node:test');
const assert = require('node:assert/strict');
const { greets, isMuted, mute, toggled, unmute } = require('../core/mute');

const loud = { sound: true, effects: 'soft', captions: false, muted: null };

test('muting turns the voice and the sounds off, shows the words, and remembers what was set', () => {
  const change = mute(loud);
  assert.deepEqual(change, { muted: { sound: true, effects: 'soft', captions: false }, sound: false, effects: 'off', captions: true });
  const quiet = { ...loud, ...change };
  assert.equal(isMuted(quiet), true);
  assert.deepEqual(mute(quiet), {}); // muting twice changes nothing
});

test('the next press brings back exactly what was set before', () => {
  const quiet = { ...loud, ...mute(loud) };
  assert.deepEqual({ ...quiet, ...unmute(quiet) }, loud);
  assert.deepEqual({ ...quiet, ...toggled(quiet) }, loud);
  assert.deepEqual({ ...loud, ...toggled(loud) }, quiet);
  assert.deepEqual(unmute(loud), {});
});

test('turning the voice or the sounds on by hand ends the mute', () => {
  const quiet = { ...loud, ...mute(loud) };
  const byHand = { ...quiet, sound: true };
  assert.equal(isMuted(byHand), false);
  assert.deepEqual(unmute(byHand), { muted: null }); // nothing old comes back over the new choice
  assert.equal(isMuted({ ...quiet, effects: 'full' }), false);
  // muting again from there remembers the new choice
  assert.deepEqual(mute(byHand).muted, { sound: true, effects: 'off', captions: true });
});

test('someone who never had sound can be muted and unmuted without getting any', () => {
  const silent = { sound: false, effects: 'off', captions: true, muted: null };
  assert.equal(isMuted(silent), false);
  const quiet = { ...silent, ...mute(silent) };
  assert.deepEqual({ ...quiet, ...unmute(quiet) }, silent);
});

test('he says hello aloud at the start only where that was asked for', () => {
  assert.equal(greets({ sound: true }), false);
  assert.equal(greets({ sound: true, greet: false }), false);
  assert.equal(greets({ sound: true, greet: true }), true);
  assert.equal(greets({ sound: false, greet: true }), false);
});
