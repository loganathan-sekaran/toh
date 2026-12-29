const test = require('node:test');
const assert = require('node:assert');
const { listVoices, RATES } = require('../core/voices');

test('phone voice codes become readable names, English only, without repeats', () => {
  const v = (identifier, language, name = identifier, more = {}) => ({ identifier, language, name, ...more });
  const list = listVoices([
    v('en-us-x-sfg-network', 'en-US'), v('en-us-x-sfg-local', 'en-US'), v('en-in-x-ena-local', 'en-IN'), v('en-in-x-ena-local', 'en-IN'),
    v('ta-in-x-tac-local', 'ta-IN'), v('com.apple.Samantha', 'en-US', 'Samantha'), v('google-uk', 'en_GB', 'Google UK English Female', { localService: false }), v('x', undefined), null,
  ]);
  assert.deepEqual(list.map((x) => x.id).sort(), ['com.apple.Samantha', 'en-in-x-ena-local', 'en-us-x-sfg-local', 'en-us-x-sfg-network', 'google-uk']);
  assert.equal(new Set(list.map((x) => x.name)).size, list.length);
  const by = Object.fromEntries(list.map((x) => [x.id, x]));
  assert.equal(by['en-in-x-ena-local'].name, 'Indian English 1');
  assert.equal(by['com.apple.Samantha'].name, 'Samantha');
  assert.ok(by['en-us-x-sfg-network'].about.includes('needs internet') && by['google-uk'].about.includes('needs internet'));
  assert.equal(by['en-us-x-sfg-local'].about, 'works offline');
  assert.deepEqual(listVoices([]), []);
  assert.ok(RATES.slower < RATES.normal && RATES.normal < RATES.faster);
  const { SPEEDS, nextSpeed } = require('../core/voices');
  assert.deepEqual(Object.keys(SPEEDS), Object.keys(RATES), 'every speed has a sign');
  for (const [name, sign] of Object.entries(SPEEDS)) assert.ok(Math.abs(RATES[name] / RATES.normal - parseFloat(sign)) < 0.03, sign);
  assert.equal(nextSpeed('normal'), 'faster'); assert.equal(nextSpeed('fastest'), 'slower'); assert.equal(nextSpeed('gone'), 'slower');
  const { speedOf } = require('../classes');
  assert.deepEqual(['kg', '2', '3', '5', '6', 'none', null].map((g) => speedOf(null, g)), ['slower', 'slower', 'gentle', 'gentle', 'normal', 'normal', 'normal'], 'young children are spoken to more slowly');
  assert.equal(speedOf('faster', 'kg'), 'faster', 'unless they chose a speed');
});

test('after a pause the reading goes on at the start of the word it was in', () => {
  const { wordAt } = require('../core/voices');
  const text = 'A model learns from examples.';
  assert.equal(wordAt(text, 0), 0);
  assert.equal(text.slice(wordAt(text, 10)), 'learns from examples.', 'inside a word');
  assert.equal(text.slice(wordAt(text, 8)), 'learns from examples.', 'at its first letter');
  assert.equal(text.slice(wordAt(text, 7.9)), 'model learns from examples.');
  assert.equal(text.slice(wordAt(text, 27)), 'examples.', 'the last word is still said');
  assert.equal(wordAt(`${text} `, 999), 0, 'nothing left: from the beginning');
  assert.equal(wordAt(text, -5), 0);
});

test('the word and the sentence being read are found', () => {
  const { spotAt } = require('../core/voices');
  const { CONCEPTS } = require('../concepts');
  const text = 'It costs 3.5 points. "Really?" Yes, it does!', cut = (r) => r && text.slice(...r);
  assert.equal(cut(spotAt(text, 3).word), 'costs');
  assert.equal(cut(spotAt(text, 3).sentence), 'It costs 3.5 points.', 'a point inside a number ends nothing');
  assert.equal(spotAt(text, 2).word, null, 'between two words');
  assert.equal(cut(spotAt(text, text.indexOf('Really')).sentence), '"Really?"');
  assert.equal(cut(spotAt(text, text.indexOf('does')).sentence), 'Yes, it does!');
  // every place in everything he reads belongs to a sentence, and the sentences leave nothing out
  for (const ideas of Object.values(CONCEPTS)) for (const { say } of ideas) for (const m of say.matchAll(/\S+/g)) {
    const { word, sentence } = spotAt(say, m.index);
    assert.deepEqual(word, [m.index, m.index + m[0].length]);
    assert.ok(sentence && sentence[0] <= word[0] && sentence[1] >= word[1], say);
  }
});

test('sounds: off is off, small ones stay small, and his voice comes first', () => {
  const { loudness, SMALL } = require('../core/loudness');
  const fs = require('fs'), path = require('path');
  const files = fs.readdirSync(path.join(__dirname, '../assets/sounds')).map((f) => f.replace('.mp3', ''));
  for (const name of files) {
    assert.equal(loudness('off', name, false), 0);
    assert.ok(loudness('soft', name, false) < loudness('full', name, false) && loudness('full', name, false) <= 1);
    assert.ok(loudness('soft', name, true) < loudness('soft', name, false) / 2);
  }
  assert.ok(SMALL.every((n) => files.includes(n)) && loudness('soft', 'slide', false) < loudness('soft', 'pass', false));
  assert.equal(loudness(undefined, 'right', false), loudness('soft', 'right', false), 'settings from before there were sounds');
  // every sound that is asked for exists, and every file is used
  const root = path.join(__dirname, '..'), code = [...fs.readdirSync(root), ...fs.readdirSync(path.join(root, 'lessons')).map((f) => `lessons/${f}`)].filter((f) => f.endsWith('.js')).map((f) => fs.readFileSync(path.join(root, f), 'utf8')).join('\n');
  const asked = new Set([...code.matchAll(/[sS]ound\(([^()]*(?:\([^()]*\)[^()]*)*)\)/g)].flatMap((m) => [...m[1].matchAll(/'([a-z]+)'/g)].map((x) => x[1])));
  // the moves from one screen to another name theirs in one place
  for (const [, name] of fs.readFileSync(path.join(root, 'core/transitions.js'), 'utf8').matchAll(/'([a-z]+)'/g)) asked.add(name);
  for (const name of files) assert.ok(asked.has(name), `${name} is never played`);
});

test('a sentence back and a sentence on', () => {
  const { stopBeside, stopsOf } = require('../core/voices');
  const { CONCEPTS } = require('../concepts');
  const words = 'One is 3.5 long. Is two? Three!', text = `Let us begin, Asha. Numbers. ${words}`, stops = stopsOf(text, words), at = (part) => text.indexOf(part);
  assert.deepEqual(stops.map((i) => text.slice(i, i + 5)), ['Let u', 'One i', 'Is tw', 'Three']);
  assert.equal(stopBeside(stops, at('Numbers'), 1), at('One'));
  assert.equal(stopBeside(stops, at('long'), 1), at('Is two'));
  assert.equal(stopBeside(stops, at('two'), -1), at('One'));
  assert.equal(stopBeside(stops, at('One'), -1), 0);
  assert.equal(stopBeside(stops, 3, -1), -1, 'before the first comes the idea before');
  assert.equal(stopBeside(stops, at('Three'), 1), null, 'after the last the idea is over');
  assert.equal(stopBeside(stops, text.length, -1), at('Is two'), 'from the end');
  // going on through any idea meets each sentence once
  for (const ideas of Object.values(CONCEPTS)) for (const { term, say } of ideas) {
    const all = stopsOf(`${term}. ${say}`, say), seen = [0];
    for (let i = stopBeside(all, 0, 1); i !== null; i = stopBeside(all, i, 1)) seen.push(i);
    assert.deepEqual(seen, all);
  }
});
