// What the texts of the lessons say about other places in the app has to be so.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const { LEVELS, LESSONS } = require('../path');
const { STOPS } = require('../core/tour');

test('no idea promises a lesson that is there already, or speaks of a level by its old name', () => {
  for (const [key, ideas] of Object.entries(CONCEPTS)) for (const { term, see } of ideas) {
    if (!see) continue;
    assert.ok(!/planned|coming soon/i.test(see), `${key}, ${term}: ${see}`);
    assert.ok(!/\bLevel \d/.test(see), `${key}, ${term}: ${see}`);
    const layer = see.match(/\bLayer (\d)/);
    if (layer) assert.ok(LEVELS.some((level) => level.name.startsWith(`Layer ${layer[1]}:`)), see);
  }
  const names = LESSONS.map((lesson) => lesson.name), see = (term) => CONCEPTS.networks.find((idea) => idea.term === term).see;
  for (const term of ['Attention and transformers', 'Autoencoder', 'Generative networks']) assert.ok(names.some((name) => see(term).startsWith(name)), `${term}: ${see(term)}`);
});

test('the reasons fit their questions: as many answers as there are, and one that is about the task', () => {
  const all = Object.values(PRACTICE).flat().map((q) => (typeof q === 'function' ? q(() => 0) : q));
  for (const q of all) for (const { why } of q.options) assert.ok(!/of these three/i.test(why), `${q.ask}: ${why}`);
  const speech = all.find((q) => /recordings of speech/.test(q.ask));
  assert.match(speech.options.find((o) => /only labels/.test(o.text)).why, /one label/);
});

test('the tour names the speaker button as it looks', () => {
  assert.ok(STOPS.every((stop) => !/tap Read aloud/.test(stop.text)));
  assert.ok(STOPS.some((stop) => /tap the speaker/.test(stop.text)));
});
