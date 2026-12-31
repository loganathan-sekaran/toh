const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { CONCEPTS } = require('../concepts');
const { spotAt } = require('../core/voices');
const { actorsAt, between, cueAt, faults, sentencesOf } = require('../core/stage');
const { SCENES, scenesFor } = require('../scenes');

const files = (folder) => fs.readdirSync(path.join(__dirname, '../assets', folder)).map((f) => f.replace(/\.\w+$/, ''));
const KNOWN = { model: [...files('models'), ...files('chess')], loop: files('films'), pico: files('mascot') };
const DONE = Object.keys(CONCEPTS); // the lessons that have a scene for every sentence: all of them, in every class
// what he says in the lessons, and on the pages of the tour
const said = [...Object.values(CONCEPTS).flat().map((idea) => idea.say), ...require('../core/tour').STOPS.filter((stop) => stop.kind !== 'spot').map((stop) => stop.text)];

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

const REELS = require('../scripts/films.json');

test('every film is listed with its shape, is shown somewhere, and fits on the stage', () => {
  assert.deepEqual(Object.keys(REELS).sort(), [...KNOWN.loop].sort());
  const played = Object.entries(SCENES).flatMap(([sentence, scene]) => scene.filter((a) => a.kind === 'loop').map((a) => ({ sentence, ...a })));
  assert.deepEqual(Object.keys(REELS).filter((name) => !played.some((a) => a.name === name)), [], 'films that no scene shows');
  for (const { sentence, name, x, y, size } of played) {
    const [shape] = REELS[name], wide = size * Math.min(1, shape) / 2, tall = size * Math.min(1, 1 / shape) / 2;
    assert.ok(x - wide > -4 && x + wide < 104 && y - tall > -4 && y + tall < 62, `${name} leaves the stage: ${sentence}`);
  }
});

test('the ideas of training and measuring are shown at work', () => {
  const shows = (sentence, name) => SCENES[sentence].some((a) => a.kind === 'loop' && a.name === name);
  assert.ok(shows('When every example was used once, one epoch is over.', 'batches'));
  assert.ok(shows('The validation loss falls and then begins to rise, for example eight, five, four, five, six.', 'drifting'));
  assert.ok(shows('That makes four outcomes.', 'mailing'));
  assert.ok(shows('Above the threshold the model says yes, and below it no.', 'sliding'));
  assert.ok(shows('Two pictures of one person give lists that are alike.', 'matching'));
  assert.ok(shows('Pictures of two people give lists that differ.', 'differing'));
  assert.ok(shows('That is liveness.', 'spoofing'));
});
