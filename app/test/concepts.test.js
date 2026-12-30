const test = require('node:test');
const assert = require('node:assert');
const { CONCEPTS } = require('../concepts');
const { GAMES } = require('../games');
const { TRAINED } = require('../lessons');
const { CLASSES, baseOf, gradeOf, hasWords, isEasy, isSmall, onPath, spoken } = require('../classes');
const PLAIN = Object.fromEntries(Object.entries(CONCEPTS).filter(([key]) => !key.includes('@')));
const PROPS = ['networks', 'line', 'boundary', 'flowers', 'clusters', 'digits', 'squeeze', 'letters', 'meanings', 'mood', 'attention', 'maze', 'river', 'hanoi', 'gan', 'diffusion', 'tree', 'tokens', 'nextword', 'rag', 'agent', 'lab', 'chess', 'chest', 'trophy', 'rocket', 'mix', 'bell', 'fire', 'medal'];

// The tabs a `see` line may point to in each lesson.
const { COURSES } = require('../courses');
const TABS = { basics: ['Quiz'], networks: ['Quiz'], ...Object.fromEntries(COURSES.map((l) => [l.key, ['Quiz']])), hanoi: ['Watch', 'Inside', 'Scores', 'Tries', 'Quiz', 'Design'], river: ['Watch', 'Inside', 'Scores', 'Tries', 'Quiz', 'Design'], digits: ['Watch', 'Inside', 'Scores', 'Test', 'Quiz', 'Design'] };

for (const lesson of TRAINED) TABS[lesson.key] = ['Watch', 'Scores', ...(lesson.test ? ['Test'] : []), 'Quiz', 'Design'];

test('every lesson introduces its ideas, each with words to say, a picture, and where to see it', () => {
  assert.deepEqual(Object.keys(PLAIN).sort(), ['basics', 'digits', 'hanoi', 'networks', 'river', ...COURSES.map((l) => l.key), ...TRAINED.map((l) => l.key)].sort());
  // every puzzle the app can show has its ideas, or the lesson could not open
  for (const key of Object.keys(GAMES)) assert.ok(CONCEPTS[key], key);
  for (const [lesson, concepts] of Object.entries(PLAIN)) {
    assert.ok(concepts.length >= 4, lesson);
    assert.equal(new Set(concepts.map((k) => k.term)).size, concepts.length, `${lesson}: no idea twice`);
    for (const k of concepts) {
      assert.ok(k.term.length > 3 && k.see.length > 10, k.term);
      // a pointer of the form "Tab: ..." or "Tab, ..." must name a tab this lesson has
      const named = k.see.match(/^([A-Z][a-z]+)[:,]/);
      if (named && ['Watch', 'Inside', 'Tries', 'Test', 'Why', 'Setup', 'Attempts', 'Ideas', 'Quiz', 'Scores', 'Design'].includes(named[1])) assert.ok(TABS[lesson].includes(named[1]), `${k.term}: no ${named[1]} tab in ${lesson}`);
      // spoken aloud: whole sentences, no symbols a voice would stumble over, not too long
      assert.ok(k.say.length > 60 && k.say.length < 330 && /[.]$/.test(k.say), `${k.term}: ${k.say.length} characters`);
      assert.ok(!/[%()\[\]{}<>=*_#]|\d+x\d+/.test(k.say), `${k.term}: plain words only`);
      const p = k.picture;
      assert.ok(['flow', 'bars', 'grid', 'cards', 'dots', 'words'].includes(p.kind) && p.note, k.term);
      if (p.kind === 'flow') assert.ok(p.boxes.length >= 3 && p.boxes.length <= 5, k.term);
      if (p.kind === 'bars') assert.ok(p.labels.length === p.from.length && p.labels.length === p.to.length && [...p.from, ...p.to].every((v) => v >= 0 && v <= 1), k.term);
      if (p.kind === 'grid') assert.ok(['pixels', 'window', 'blocks', 'nudge'].includes(p.mode), k.term);
      if (p.kind === 'dots') assert.ok([...(p.dots || []), ...(p.movers || []).flatMap((m) => [m[0], m[1]])].every(([x, y]) => Math.abs(x) <= 1 && Math.abs(y) <= 1), k.term);
      if (p.kind === 'words') assert.ok(p.words.length === p.weights.length && p.words.length <= 9 && p.weights.every((v) => v >= 0 && v <= 1), k.term);
      if (p.kind === 'cards') assert.ok(p.count > 0 && p.count <= 16, k.term);
    }
  }
});

test('every class has words for every lesson, and a lesson of its own', () => {
  for (const grade of CLASSES) {
    const keys = Object.keys(CONCEPTS).filter((k) => gradeOf(k) === grade);
    assert.equal(keys.length, Object.keys(PLAIN).filter((l) => hasWords(l, grade)).length + 1, grade);
    assert.ok(keys.length >= 23, grade);
    for (const key of keys) {
      const ideas = CONCEPTS[key], small = isSmall(grade);
      assert.ok(ideas.length >= (small ? 3 : 4), key);
      assert.equal(new Set(ideas.map((i) => i.term)).size, ideas.length, `${key}: no idea twice`);
      for (const { term, say, picture: p } of ideas) {
        assert.ok(say.length >= 40 && say.length < (isEasy(grade) ? 235 : 330) && /[.!?]$/.test(say), `${key}, ${term}: ${say.length}`);
        assert.ok(!/[%()\[\]{}<>=*_#]|\d+x\d+/.test(say), `${key}, ${term}: plain words only`);
        assert.equal(spoken(say), say, `${key}, ${term}: no pictures in what is read aloud`);
        // short sentences for the young
        const longest = Math.max(...say.split(/[.!?]\s+/).map((s) => s.split(' ').length));
        assert.ok(longest <= (small && onPath(baseOf(key), grade) ? 16 : isEasy(grade) ? 24 : 40), `${key}, ${term}: a sentence of ${longest} words`);
        assert.ok(['flow', 'bars', 'grid', 'cards', 'dots', 'words', 'row', 'prop'].includes(p.kind) && p.note, term);
        if (p.kind === 'flow') assert.ok(p.boxes.length >= 3 && p.boxes.length <= 5, term);
        if (p.kind === 'bars') assert.ok(p.labels.length === p.from.length && p.labels.length === p.to.length && [...p.from, ...p.to].every((v) => v >= 0 && v <= 1), term);
        if (p.kind === 'prop') assert.ok(PROPS.includes(p.name), p.name);
        if (p.kind === 'words') assert.equal(p.words.length, p.weights.length, term);
      }
    }
  }
});
