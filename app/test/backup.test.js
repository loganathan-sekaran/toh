const test = require('node:test');
const assert = require('node:assert');
const { fileName, pack, unpack } = require('../core/backup');

const profiles = { active: 'k2', list: ['first', 'k2'], before: 'first' };
const people = {
  first: { settings: { goal: 30 }, learner: { name: 'Asha' }, journey: { days: { '2026-12-01': 2 } }, progress: { basics: { right: 5, of: 6 }, data: { right: 3, of: 6 } }, quizzes: {}, challenges: { best: {}, days: {} }, lab: { projects: [] } },
  k2: { settings: { goal: 50 }, learner: { name: 'Ravi' }, journey: { days: {} }, progress: { 'basics@3': { right: 4, of: 5 } }, lab: { projects: [] } },
};
const themes = { own: [{ key: 'own1', name: 'Mine' }] };

test('a backup holds every profile and comes back as it was', () => {
  const text = pack(profiles, people, themes, '2026-12-27'), back = unpack(text);
  assert.equal(back.error, undefined);
  assert.deepEqual(back.profiles, { active: 'k2', list: ['first', 'k2'], before: null });
  assert.deepEqual(back.people.first, people.first);
  assert.deepEqual(back.people.k2, people.k2);
  assert.deepEqual(back.themes, themes);
  assert.equal(back.made, '2026-12-27');
  assert.equal(back.lessons, 3);
  assert.equal(fileName('2026-12-27'), 'easy-learn-ai-backup-2026-12-27.json');
});

test('what is no backup is refused in plain words, and nothing unknown is taken from one', () => {
  assert.match(unpack('hello').error, /cannot be read/);
  assert.match(unpack('{"kind":"something else"}').error, /not a backup/);
  assert.match(unpack(JSON.stringify({ kind: 'easy-learn-ai-backup', version: 99 })).error, /newer version/);
  assert.match(unpack(JSON.stringify({ kind: 'easy-learn-ai-backup', version: 1, profiles: { active: 'a', list: ['a', 'b'] }, people: { a: {} } })).error, /damaged/);
  const odd = JSON.parse(pack(profiles, people, themes, '2026-12-27'));
  odd.people.first.secret = { x: 1 }; odd.people.first.progress = 'none'; odd.themes = 7; odd.profiles.list.push('BAD ID');
  const back = unpack(JSON.stringify(odd));
  assert.equal(back.people.first.secret, undefined);
  assert.equal(back.people.first.progress, undefined); // not an object: left out, and the app's own empty value stands
  assert.deepEqual(back.themes, { own: [] });
  assert.deepEqual(back.profiles.list, ['first', 'k2']);
});
