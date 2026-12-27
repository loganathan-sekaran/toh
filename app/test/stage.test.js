const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { CONCEPTS } = require('../concepts');
const { spotAt } = require('../core/voices');
const { actorsAt, between, cueAt, faults, sentencesOf } = require('../core/stage');
const { SCENES, scenesFor } = require('../scenes');

const files = (folder) => fs.readdirSync(path.join(__dirname, '../assets', folder)).map((f) => f.replace('.png', ''));
const KNOWN = { model: [...files('models'), ...files('chess')], loop: [...files('films'), ...files('props')], pico: files('mascot') };
// The lessons that have a scene for every sentence, in every class: all but those still waiting
// for theirs, which show their simple pictures until then.
const WAITING = require('../courses').COURSES.map((l) => l.key);
const DONE = Object.keys(CONCEPTS).filter((key) => !WAITING.includes(key.split('@')[0]));
const said = Object.values(CONCEPTS).flat().map((idea) => idea.say);

test('every sentence of a finished lesson has a scene, and every scene has its sentence', () => {
  for (const lesson of DONE) for (const { term, say } of CONCEPTS[lesson]) assert.ok(scenesFor(say), `${lesson}, ${term}`);
  const all = new Set(said.flatMap((say) => sentencesOf(say).map(([a, b]) => say.slice(a, b))));
  for (const sentence of Object.keys(SCENES)) assert.ok(all.has(sentence), `nobody says: ${sentence}`);
});

test('scenes use words that are in their sentence, and models that exist', () => {
  for (const [sentence, scene] of Object.entries(SCENES)) assert.deepEqual(faults(scene, sentence, KNOWN), [], sentence);
  // no such model, off the stage, no such word, and nothing to see at the end
  assert.equal(faults([{ kind: 'model', name: 'unicorn', x: 500, y: 0, on: 'moon' }], 'A cat.', KNOWN).length, 4);
});

test('sentences are cut in the same place as the shading of the caption', () => {
  for (const say of new Set(said)) for (const [from, to] of sentencesOf(say)) assert.deepEqual(spotAt(say, from).sentence, [from, to]);
});

test('things come in, change and go at their word', () => {
  const sentence = 'A cat meets a cat, then a dog.', at = (index) => actorsAt([
    { kind: 'model', name: 'cat', x: 1, y: 1, on: 'cat#2', off: 'dog' }, { kind: 'chip', text: 'one', x: 5, y: 5, go: [['cat', { x: 9 }], ['dog', { text: 'two' }]] }], sentence, index);
  assert.equal(cueAt(sentence, 'cat'), 2);
  assert.equal(cueAt(sentence, 'cat#2'), 14);
  assert.equal(cueAt(sentence, 'bird'), -1);
  assert.deepEqual(at(-1).map((a) => a.here), [false, true]);
  assert.deepEqual(at(14).map((a) => a.here), [true, true]);
  assert.deepEqual(at(30).map((a) => a.here), [false, true]);
  assert.deepEqual([at(0)[1].state.x, at(3)[1].state.x, at(30)[1].state.text], [5, 9, 'two']);
  assert.equal(new Set(at(0).map((a) => a.key)).size, 2);
});

test('one scene flows into the next, and the stage is never empty', () => {
  const cat = { key: 'cat', here: true }, dog = { key: 'dog', here: true }, soon = { key: 'bird', here: false }, bird = { key: 'bird', here: true };
  // nothing new has come yet: everything stays
  assert.deepEqual(between([cat, dog], [soon]).filter((a) => a.here).map((a) => a.key), ['cat', 'dog']);
  assert.deepEqual(between([cat, dog], [{ ...cat, here: false }]).filter((a) => a.here).map((a) => a.key), ['cat', 'dog']);
  // the bird comes in, the dog leaves, and the cat, which is in both, stays
  assert.deepEqual(between([cat, dog], [cat, bird]).map((a) => [a.key, a.here, !!a.gone]), [['dog', false, true], ['cat', true, false], ['bird', true, false]]);
  // no two things with one name, or one would take the place of the other
  for (const [sentence, scene] of Object.entries(SCENES)) { const keys = actorsAt(scene, sentence, 0).map((a) => a.key); assert.equal(new Set(keys).size, keys.length, sentence); }
});
