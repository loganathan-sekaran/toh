// What a learner is told about a model before its training (meet/), and the training of one neuron, part by part.
const test = require('node:test');
const assert = require('node:assert');
const { BY_KEY } = require('../lessons');
const { LESSONS } = require('../path');
const MODELS = require('../meet/models');
const LINE = require('../lessons/line-model');
const { boxOf, crowded, edgeOf, sizeOf, HIGH, WIDE } = require('../core/diagram');
const { WORDS } = require('../core/words');
const { Line, PARTS } = require('../core/line');
const { NAMES, sayPart, short, sums, thousand } = require('../lessons/neuron-words');

const ALL = { line: { pages: LINE }, ...MODELS }, OWN = ['model', 'input', 'learned', 'output', 'truth', 'error', 'back', 'rate', 'round'];
const ROLES = ['what', 'why', ...OWN]; // one neuron says both of these on its first page
const text = (key, role) => ALL[key].pages.filter((p) => p.role === role).map((p) => p.say).join(' ');

test('every lesson that trains a model explains it first', () => {
  for (const key of [...Object.keys(BY_KEY), 'digits', 'river', 'hanoi']) assert.ok(ALL[key], `${key} has no pages in meet/models.js`);
  for (const key of Object.keys(ALL)) assert.ok(LESSONS.some((l) => l.key === key), `${key} is no lesson`);
});

test('no explanation leaves out a question, and each page is short enough to read', () => {
  for (const [key, { pages }] of Object.entries(ALL)) {
    assert.deepEqual([...new Set(pages.map((p) => p.role))], key === 'line' ? OWN : ROLES, key);
    assert.equal(new Set(pages.map((p) => p.name)).size, pages.length, `${key}: two pages of one name`);
    for (const p of pages) { assert.ok(p.say.length >= 60 && p.say.length <= 270, `${key}, ${p.name}: ${p.say.length} characters`); assert.ok(p.name.length <= 30, p.name); }
  }
});

test('the pages speak only of parts and wires that are drawn', () => {
  for (const [key, { pages, parts, wires }] of Object.entries(MODELS)) {
    const wired = (a, b) => wires.some(([x, y]) => x === a && y === b);
    for (const [a, b] of wires) assert.ok(parts[a] && parts[b], `${key}: ${a} to ${b}`);
    for (const p of pages.filter((page) => page.own)) for (const [a, b] of p.own.wires) assert.ok(p.own.parts[a] && p.own.parts[b], `${key}, ${p.name}: ${a} to ${b}`);
    for (const p of pages) {
      for (const id of p.lit || []) assert.ok(parts[id], `${key}, ${p.name}: ${id}`);
      for (const [a, b] of p.run || []) assert.ok(wired(a, b), `${key}, ${p.name}: no wire from ${a} to ${b}`);
      for (const [a, b] of p.back || []) assert.ok(parts[a] && parts[b], `${key}, ${p.name}: ${a} to ${b}`);
    }
  }
});

test('nothing in a drawing lies on something else or stands out of it', () => {
  for (const [key, model] of Object.entries(MODELS)) { assert.deepEqual(crowded(model), [], key); for (const p of model.pages) if (p.own) assert.deepEqual(crowded(p.own), [], `${key}, ${p.name}`); }
  assert.equal(crowded({ parts: { a: { x: 50, y: 25, text: 'one' }, b: { x: 52, y: 25, text: 'two' } } }).length, 1); // and it would be seen
  assert.match(crowded({ parts: { a: { x: 50, y: 25, text: 'much too long to stand in this field at all, whatever' } } })[0], /stands out/);
});

test('a part is moved into the field, and a wire ends at the edge of a part', () => {
  const box = boxOf({ x: 0, y: 0, text: 'corner', label: 'name' });
  assert.ok(box.left >= 0 && box.top >= 0 && box.right < WIDE && box.low < HIGH);
  const a = boxOf({ x: 20, y: 25, text: 'a' }), b = boxOf({ x: 80, y: 25, text: 'b' });
  assert.ok(edgeOf(a, b)[0] > a.x + a.w / 2 && edgeOf(b, a)[0] < b.x - b.w / 2);
  assert.deepEqual(edgeOf(a, a), [a.x, a.y]);
  assert.equal(sizeOf({ kind: 'words', w: 80 }, 'one two three four').rows.length, 3);
});

test('the numbers in the explanations are those of the models', () => {
  const made = (key) => BY_KEY[key].create(BY_KEY[key].defaults, 1), says = (key, role, v) => assert.ok(text(key, role).includes(v === 9 ? 'nine' : v.toLocaleString('en-US')), `${key}, ${role}: ${v}`);
  for (const key of ['boundary', 'flowers', 'squeeze', 'nextword']) says(key, 'learned', made(key).net.size());
  says('diffusion', 'learned', made('diffusion').net.size());
  const letters = made('letters'); says('letters', 'learned', Object.values(letters.w).reduce((s, w) => s + w.length, 0));
  const attention = made('attention'); says('attention', 'learned', attention.q.length + attention.k.length);
  says('maze', 'learned', made('maze').q.length * 4);
  says('meanings', 'input', made('meanings').vocab.length); says('nextword', 'output', made('nextword').vocab.length);
  const { forger, detective } = made('gan'); for (const net of [forger, detective]) assert.ok(Math.abs(net.size() - 700) < 80, `${net.size()}`);
  // the learning rate that a lesson begins with
  for (const key of ['boundary', 'flowers', 'squeeze', 'letters', 'meanings', 'attention', 'nextword', 'gan', 'diffusion', 'chess']) says(key, 'rate', BY_KEY[key].defaults.rate);
});

test('one neuron: the sums on its pages can be checked', () => {
  const sim = new Line(BY_KEY.line.defaults, 1); sim.step();
  const r = sim.look(), all = LINE.map((p) => p.say).join(' ');
  for (const v of [`${short(r.x)} × ${short(r.w)} + ${short(r.b)} = ${short(r.guess)}`, `${short(r.guess)} - ${short(r.y)} = ${short(r.error)}`]) assert.ok(all.includes(v), v);
});

test('a correction goes through its seven parts, and only the last one changes the numbers', () => {
  const slow = new Line(BY_KEY.line.defaults, 1), fast = new Line(BY_KEY.line.defaults, 1);
  assert.equal(PARTS.length, NAMES.length);
  for (let round = 0; round < 3; round++) {
    const before = [slow.w, slow.b];
    PARTS.forEach((_, i) => { const over = slow.walk(); assert.equal(slow.part, i); assert.equal(over, i === PARTS.length - 1); if (!over) assert.deepEqual([slow.w, slow.b], before); });
    fast.step();
    assert.deepEqual([slow.w, slow.b, slow.steps], [fast.w, fast.b, fast.steps]);
  }
  assert.equal(slow.trail.length, 3);
  // One step in the middle of a correction finishes it, and does not make two
  slow.walk(); slow.walk(); slow.step(); assert.equal(slow.steps, 4); assert.equal(slow.part, PARTS.length - 1);
});

test('the followed house: every sum is right as it is written, and the average blame moves the numbers', () => {
  for (const rate of [0.1, 0.7]) {
    const sim = new Line({ ...BY_KEY.line.defaults, rate }, 2);
    for (let i = 0; i < 12; i++) {
      const r = sim.look(), n = Number;
      // from 100 on, numbers are written without places
      if (Math.abs(r.guess) < 99 && Math.abs(r.weighed) < 99) assert.ok(Math.abs(n(short(r.weighed)) + n(short(r.b)) - n(short(r.guess))) < 0.006, JSON.stringify(r));
      if (Math.abs(r.guess) < 90) assert.ok(Math.abs(n(short(r.guess)) - n(short(r.y)) - n(short(r.error))) < 0.006);
      assert.ok(Math.abs(r.after.w - (r.w - rate * r.slope.w)) < 1e-9);
      for (let part = 0; part < PARTS.length; part++) assert.ok(sayPart(r, part).length <= 150, sayPart(r, part));
      assert.equal(sums(r).length, 10);
      // the average can be worked out from the houses as they are written
      const blames = r.houses.map((h) => { assert.ok(Math.abs(h.off * h.size - h.blame) < 0.0051); return h.blame; });
      assert.equal(r.houses.length, r.n); assert.equal(r.houses[r.at].off, r.error);
      assert.ok(Math.abs(blames.reduce((a, b) => a + b, 0) - r.total.w) < 0.006);
      if (Math.abs(r.total.w) < 99 * r.n) { assert.ok(Math.abs(r.total.w / r.n - r.slope.w) < 0.011, `${r.total.w} ${r.slope.w}`); assert.ok(Math.abs(r.total.b / r.n - r.slope.b) < 0.011); }
      sim.step(); assert.ok(Math.abs(sim.miss(sim.train) - r.missAfter) < 1e-9);
    }
  }
});

test('other models of that lesson, and a neuron that flew off, have no parts', () => {
  const average = new Line({ ...BY_KEY.line.defaults, model: 'average' }, 1);
  assert.equal(average.inParts, false); assert.equal(average.walk(), true); assert.equal(average.steps, 1);
  const wild = new Line({ ...BY_KEY.line.defaults, rate: 0.7 }, 1); wild.w = 1e9; wild.step(); assert.equal(wild.inParts, false);
  assert.equal(short(1e6), 'huge'); assert.equal(short(123.4), '123'); assert.equal(short(-0.001), '0.00');
  assert.equal(thousand(1e5), 'far too much'); assert.equal(thousand(-2.02), '202 thousand');
});

test('the status says which part it is while it goes slowly', () => {
  const sim = new Line(BY_KEY.line.defaults, 1), said = () => BY_KEY.line.status(sim, BY_KEY.line.defaults);
  sim.slow = true; sim.walk(); assert.equal(said(), sayPart(sim.round, 0)); sim.walk(); assert.equal(said(), sayPart(sim.round, 1));
  sim.slow = false; assert.notEqual(said(), sayPart(sim.round, 1));
});

test('a word of the trade is explained on the page where it comes up first, and only there', () => {
  for (const [key, { pages }] of Object.entries(MODELS)) {
    const seen = pages.flatMap((p) => p.words.map(([word]) => word));
    assert.equal(new Set(seen).size, seen.length, key);
    for (const [word, find] of WORDS) { const first = pages.findIndex((p) => find.test(p.say)); if (first >= 0) assert.ok(pages[first].words.some(([w]) => w === word), `${key}: ${word}`); }
    for (const p of pages) assert.ok(p.words.length <= 4, `${key}, ${p.name}: ${p.words.length} new words at once`);
  }
  for (const [word, , means] of WORDS) assert.ok(means.length <= 80 && !means.endsWith('.'), word);
});

test('every model begins with what it is and what it is for', () => {
  for (const [key, { pages }] of Object.entries(MODELS)) {
    assert.match(pages[0].name, /^What is /, key); assert.equal(pages[1].name, 'What is it for?', key);
    assert.equal(Object.keys(pages[1].own.parts).length, 4, `${key}: three uses`); assert.ok(pages[0].own.wires.length, key);
  }
});
