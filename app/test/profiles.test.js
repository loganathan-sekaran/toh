const test = require('node:test');
const assert = require('node:assert');
const { ALONE, FIRST, PERSONAL, added, removed, sound, storageKey, switched } = require('../core/profiles');

test('what was there before becomes the first profile, and nobody shares a place', () => {
  for (const name of [...PERSONAL, 'met', 'themes', 'profiles']) assert.equal(storageKey(name, FIRST), `ai-tutor:${name}`);
  const p = added(added(ALONE, 'a1'), 'b2'), places = p.list.flatMap((id) => PERSONAL.map((name) => storageKey(name, id)));
  assert.equal(new Set(places).size, 3 * PERSONAL.length);
  assert.equal(storageKey('themes', 'a1'), storageKey('themes', FIRST), 'own themes and the greeting belong to the device');
});

test('adding, switching and deleting', () => {
  assert.deepEqual(ALONE.list, [FIRST]);
  const two = added(ALONE, 'a1');
  assert.deepEqual(two, { active: 'a1', list: [FIRST, 'a1'], before: FIRST });
  assert.deepEqual(removed(two, 'a1'), ALONE, 'a new one that is given up leads back');
  assert.equal(removed(ALONE, FIRST), ALONE, 'the last one stays');
  assert.equal(removed(two, 'gone'), two);
  const back = switched(two, FIRST);
  assert.equal(back.active, FIRST);
  assert.equal(switched(back, 'gone'), back);
  assert.equal(removed(back, 'a1').active, FIRST);
  assert.equal(removed(back, FIRST).active, 'a1', 'also the first can go, and somebody is always in use');
  const three = switched(added(two, 'b2'), 'a1');
  assert.equal(removed(three, 'a1').active, FIRST);
  assert.equal(added(two, 'a1'), two);
});

test('damaged records still open the app', () => {
  assert.deepEqual(sound(null), ALONE);
  assert.deepEqual(sound({ list: [] }), ALONE);
  assert.deepEqual(sound({ list: ['a1', 'a1', 5, 'x y'], active: 'zz', before: 'zz' }), { active: 'a1', list: ['a1'], before: null });
  assert.deepEqual(sound({ list: [FIRST, 'a1'], active: 'a1' }).active, 'a1', 'the one used last');
});
