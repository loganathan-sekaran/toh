const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { ASK, END, GUIDE, STEPS, STOPS, after, captionPlace, due, markedAt, sceneOf, spoken } = require('../core/tour');

test('every page of the tour has a title, a short text and pictures that the app has', () => {
  const pictures = fs.readFileSync(path.join(__dirname, '..', 'Mascot.js'), 'utf8');
  assert.ok(STEPS.length >= 6 && STEPS.length <= 10);
  assert.equal(new Set(STEPS.map((s) => s.key)).size, STEPS.length);
  for (const step of STEPS) {
    assert.ok(step.title.length > 3 && step.title.length <= 34, step.title);
    assert.ok(step.text.length > 40 && step.text.length <= 240, `${step.key}: ${step.text.length}`);
    assert.ok(step.pico || (step.icons.length >= 2 && step.icons.length <= 4));
    for (const name of step.icons || []) assert.ok(new RegExp(`\\b${name}: require\\(|emblem`).test(pictures) && (name.startsWith('emblem') || pictures.includes(`${name}: require(`)), name);
  }
});

test('the tour tells of the main things: lessons, quiz, counters, sound and settings', () => {
  const all = STEPS.map((s) => `${s.title} ${s.text}`).join(' ');
  for (const word of ['Network', 'quiz', 'stars', 'deep dive', 'points', 'badges', 'Fine-tuning', 'mutes', 'Captions', 'Settings', 'Google']) assert.ok(all.includes(word), word);
});

test('the tour asks first, then goes through the pages, the controls and a last page', () => {
  assert.ok(ASK.title.endsWith('?') && ASK.text.length <= 140);
  assert.equal(STOPS.length, STEPS.length + GUIDE.length + 1);
  assert.deepEqual(STOPS.map((s) => s.kind), [...STEPS.map(() => 'page'), ...GUIDE.map(() => 'spot'), 'end']);
  assert.equal(STOPS[STOPS.length - 1].title, END.title);
  assert.equal(after(0, 1), 1);
  assert.equal(after(3, -1), 2);
  assert.equal(after(0, -1), 0);
  assert.equal(after(STOPS.length - 1, 1), null);
  // what is read aloud is the title and the text, and it has no signs a voice stumbles over
  for (const stop of STOPS) { assert.equal(spoken(stop), `${stop.title}. ${stop.text}`); assert.doesNotMatch(spoken(stop), /[%()[\]{}<>=*_#]/); }
});

test('the controls are shown on the home screen first and then in a lesson, each under a name that something carries', () => {
  assert.ok(GUIDE.length >= 8);
  assert.equal(new Set(GUIDE.map((g) => g.spot)).size, GUIDE.length);
  const wheres = GUIDE.map((g) => g.where);
  assert.deepEqual(wheres, [...wheres.filter((w) => w === 'home'), ...wheres.filter((w) => w === 'lesson')]);
  assert.ok(wheres.includes('home') && wheres.includes('lesson'));
  const code = ['Home.js', 'Shell.js', 'Concepts.js', 'Counters.js', 'Pager.js', 'ReadAloud.js'].map((file) => fs.readFileSync(path.join(__dirname, '..', file), 'utf8')).join('\n');
  for (const g of GUIDE) {
    assert.ok(code.includes(`useSpot('${g.spot}')`) || code.includes(`spot="${g.spot}"`), `nothing is known as ${g.spot}`);
    assert.ok(g.title.length <= 28 && g.text.length >= 30 && g.text.length <= 130, g.spot);
    assert.equal(sceneOf({ kind: 'spot', ...g }), g.where);
  }
  assert.equal(sceneOf(STOPS[0]), 'home');
  assert.equal(sceneOf(STOPS[STOPS.length - 1]), 'home');
  assert.equal(sceneOf(null), 'home');
});

test('the words about a control stand where they do not hide it, and always on the screen', () => {
  const card = { width: 340, height: 240 };
  // high on an upright phone: under it
  assert.deepEqual(captionPlace({ x: 20, y: 40, width: 100, height: 40 }, 360, 800, card), { side: 'below', left: 8, top: 94 });
  // low: above it
  let p = captionPlace({ x: 10, y: 700, width: 340, height: 60 }, 360, 800, card);
  assert.equal(p.side, 'above');
  assert.equal(p.top, 700 - 14 - 240);
  // no control to point at: in the middle
  assert.deepEqual(captionPlace(null, 360, 800, card), { side: 'middle', left: 10, top: 280 });
  // a phone on its side has no room above or below: beside it, on the side that has room
  p = captionPlace({ x: 20, y: 150, width: 200, height: 90 }, 800, 380, card);
  assert.equal(p.side, 'right');
  assert.equal(p.left, 234);
  p = captionPlace({ x: 560, y: 150, width: 220, height: 90 }, 800, 380, card);
  assert.equal(p.side, 'left');
  assert.equal(p.left, 560 - 14 - 340);
  // wherever it goes, the whole card is on the screen
  for (const [wide, tall] of [[360, 600], [360, 800], [800, 380], [320, 480]]) for (let y = 0; y < tall; y += 37) for (const w of [60, wide - 16]) {
    const q = captionPlace({ x: 8, y, width: w, height: 50 }, wide, tall, { width: Math.min(wide - 24, 340), height: 240 });
    assert.ok(q.left >= 8 && q.left + Math.min(wide - 24, 340) <= wide - 8 && q.top >= 8 && q.top + 240 <= tall - 8, JSON.stringify([wide, tall, y, w, q]));
  }
});

test('the tour comes once for each learner, when the home screen is free', () => {
  assert.equal(due({ toured: false }, true), true);
  assert.equal(due({}, true), true);
  assert.equal(due({ toured: true }, true), false);
  assert.equal(due({ toured: false }, false), false);
  assert.equal(due(null, true), false);
});

test('Professor Pico introduces himself first, and speaks the whole tour himself', () => {
  assert.match(ASK.text, /^Hello, I am Professor Pico\./);
  assert.equal(STOPS[0].title, 'I am Professor Pico');
  assert.equal(STOPS[0].pico, 'wave');
  // nobody speaks about him: no "Pico explains", no "he" and no "his"
  for (const stop of [ASK, ...STOPS]) {
    const said = `${stop.title}. ${stop.text}`;
    assert.doesNotMatch(said, /\b(he|his|him)\b/i, said);
    assert.doesNotMatch(said.replace('I am Professor Pico', ''), /Pico/, said);
  }
  // and he says "I" on the pages about what he does
  assert.ok(STEPS.filter((step) => /\b(I|me|my)\b/.test(step.text)).length >= STEPS.length - 1);
});

test('while a stop is read aloud, its title, then the sentence and the word being said are marked', () => {
  const stop = { title: 'Mute', text: 'One press turns every sound off. The next press brings it back.' };
  const whole = [{ text: stop.text, mark: null }];
  // nothing is read
  assert.deepEqual(markedAt(stop, null), { title: false, pieces: whole });
  assert.deepEqual(markedAt(stop, undefined), { title: false, pieces: whole });
  // the title is read: "Mute. " comes before the text
  assert.deepEqual(markedAt(stop, 0), { title: true, pieces: whole });
  assert.deepEqual(markedAt(stop, 5), { title: true, pieces: whole });
  // the first word of the text
  let m = markedAt(stop, 6);
  assert.equal(m.title, false);
  assert.deepEqual(m.pieces, [{ text: 'One', mark: 'word' }, { text: ' press turns every sound off.', mark: 'sentence' }, { text: ' The next press brings it back.', mark: null }]);
  // a word in the second sentence
  m = markedAt(stop, 6 + stop.text.indexOf('next'));
  assert.deepEqual(m.pieces.filter((p) => p.mark === 'word').map((p) => p.text), ['next']);
  assert.equal(m.pieces.filter((p) => p.mark).map((p) => p.text).join(''), 'The next press brings it back.');
  assert.equal(m.pieces[0].mark, null);
  // the pieces are always the whole text, in order
  for (let i = 0; i < spoken(stop).length; i++) assert.equal(markedAt(stop, i).pieces.map((p) => p.text).join(''), stop.text);
  // where the device does not say which word it is, the sentence alone is marked
  m = markedAt(stop, 6, false);
  assert.deepEqual(m.pieces.map((p) => p.mark), ['sentence', null]);
});

test('every page of the tour has a scene for each of its sentences', () => {
  const { scenesFor } = require('../scenes');
  const { sentencesOf } = require('../core/stage');
  for (const stop of STOPS.filter((s) => s.kind !== 'spot')) {
    const scenes = scenesFor(stop.text);
    assert.ok(scenes, `${stop.key} has a sentence without a scene`);
    assert.equal(scenes.length, sentencesOf(stop.text).length);
    assert.ok(scenes.length >= 2, stop.key);
  }
});

test('the tour shows the read-aloud button in the quiz of the lesson, and the other controls in its ideas', () => {
  const quiz = GUIDE.filter((g) => g.tab === 'quiz');
  assert.deepEqual(quiz.map((g) => g.spot), ['read-aloud']);
  assert.equal(quiz[0].where, 'lesson');
  assert.match(quiz[0].text, /silent/);
  assert.match(quiz[0].text, /speed/);
  for (const g of GUIDE.filter((x) => x.where === 'home')) assert.equal(g.tab, undefined);
});
