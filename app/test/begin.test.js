// What is shown of a model before its training and after it: see core/begin.js.
const test = require('node:test');
const assert = require('node:assert/strict');
const { BEGIN, beginning, counted, fresh, rateOf, sideBySide, sumOf } = require('../core/begin');
const { BY_KEY } = require('../lessons');
const { LESSONS, trains } = require('../path');

const KEYS = LESSONS.filter((l) => trains(l.key)).map((l) => l.key), TEXT = Object.fromEntries(KEYS.map((key) => [key, beginning(key)]));
const weighs = KEYS.filter((key) => BEGIN[key].first);

test('every lesson with a model has its beginning, and the texts are short enough to read', () => {
  assert.deepEqual(Object.keys(BEGIN).sort(), [...KEYS].sort());
  for (const key of KEYS) {
    const b = TEXT[key];
    for (const [name, text] of [['what', `${b.task} ${b.learns}`], ['start', b.start], ['change', b.change]]) assert.ok(text.length >= 60 && text.length <= 290, `${key}, ${name}: ${text.length} characters`);
    assert.ok(b.asked.length >= 2 && b.asked.length <= 4, key);
    for (const q of b.asked) { assert.ok(q.ask && q.says && q.truth, `${key}: ${q.ask}`); assert.ok(q.ask.length <= 75, `${key}: ${q.ask}`); }
  }
});

test('before the training most answers are wrong, and the training makes them better', { timeout: 120000 }, () => {
  for (const key of KEYS) { const { right, of } = counted(TEXT[key].asked); assert.ok(right < of, `${key} knows everything before it has learned`); }
  for (const key of Object.keys(BY_KEY).filter((k) => k !== 'chess')) {
    const lesson = BY_KEY[key], sim = fresh(key);
    while (!sim.finished && sim.steps < lesson.steps) sim.step();
    const rows = sideBySide(key, {}, 1, sim), now = counted(rows).right, was = counted(TEXT[key].asked).right;
    assert.ok(now > was, `${key}: ${was} before, ${now} after`);
    assert.deepEqual(rows.map((r) => r.before), TEXT[key].asked.map((r) => r.says), key);
  }
});

test('asking a model does not change how it learns', () => {
  for (const key of Object.keys(BY_KEY).filter((k) => !['chess', 'squeeze', 'gan', 'diffusion'].includes(k))) {
    const plain = fresh(key), asked = fresh(key);
    for (let k = 0; k < 8; k++) { if (!plain.finished) plain.step(); BEGIN[key].ask(asked); if (!asked.finished) asked.step(); }
    assert.deepEqual(asked.scores(), plain.scores(), key);
  }
});

test('the numbers it begins with are the real ones: zeros where the text says so, random ones elsewhere, and biases at zero', () => {
  for (const key of KEYS) {
    const { numbers, start } = TEXT[key];
    if (!numbers) { assert.match(start, /no weights/, key); continue; }
    if (['line', 'mood', 'maze', 'chess'].includes(key)) { assert.ok(numbers.weights.every((v) => v === 0), key); assert.match(start, /begin at 0/, key); } else { assert.ok(numbers.weights.some((v) => v !== 0), key); assert.match(start, /random/, key); }
    assert.ok((numbers.biases || []).every((v) => v === 0), key);
    assert.deepEqual(BEGIN[key].numbers(fresh(key)), numbers, `${key}: the same start again`);
  }
});

test('the sum for one weight is the first correction that the model really makes', () => {
  assert.deepEqual(TEXT.line.sum, [['The gradient: the blame of 30 houses, added up and averaged', '-134.06 ÷ 30 = -4.47'], ['Old number', '0.00'], ['New number', '0.00 - 0.1 × (-4.47) = 0.45']]);
  for (const key of weighs) {
    const real = BEGIN[key].first(fresh(key), rateOf(key)), lines = TEXT[key].sum, [, was, sign, rate, push, now] = lines[lines.length - 1][1].match(/^(-?[\d.]+) ([-+]) ([\d.]+) × \(?(-?[\d.]+)\)? = (-?[\d.]+)$/);
    assert.equal(Number(rate), BY_KEY[key] ? BY_KEY[key].defaults.rate : rateOf(key), key);
    // it can be worked out with the numbers as they are written, and it is what happened
    const places = now.split('.')[1].length, unit = 10 ** -places;
    assert.ok(Math.abs(Number(was) + (sign === '+' ? 1 : -1) * rate * push - now) <= 0.51 * unit, `${key}: ${lines[lines.length - 1][1]}`);
    assert.ok(Math.abs(now - real.after) <= 1.1 * unit, `${key}: says ${now}, is ${real.after}`);
    assert.notEqual(was, now, `${key}: the number moves`);
  }
});

test('Adam makes its very first step with 1 or -1, as the text says', () => {
  for (const key of weighs.filter((k) => /called Adam/.test(BEGIN[k].change))) assert.match(TEXT[key].sum[1][1], /= -?1\.00$/, key);
  assert.deepEqual(sumOf({ way: 'adam', rate: 0.01, before: 0.2, slope: -0.04, size: 0.04 }), [['The gradient', '-0.040'], ['Divided by its usual size', '-0.040 ÷ 0.040 = -1.00'], ['Old number', '0.20'], ['New number', '0.20 - 0.01 × (-1.00) = 0.21']]);
});

test('other settings are asked too: a task that changes changes the questions', () => {
  const ask = (key, settings) => BEGIN[key].ask(fresh(key, settings, 1));
  assert.match(ask('attention', { task: 'reverse' })[0].ask, /Say it backwards/);
  assert.match(ask('attention', { task: 'copy' })[0].ask, /Say it again/);
  assert.match(ask('tokens', { text: 'spanish' })[1].ask, /granjero/);
  assert.equal(ask('squeeze', { digits: 2 }).length, 2);
  for (const model of ['dense', 'table']) assert.equal(ask('river', { model }).length, 3);
  for (const model of ['dense', 'nearest']) assert.equal(ask('digits', { model }).length, 3);
  const sure = fresh('rag', { honest: 'yes' }); sure.step();
  assert.deepEqual(BEGIN.rag.ask(sure).map((r) => r.right), [true, true, true]);
  // a line that flew off is still told in words
  const wild = fresh('line', { rate: 0.7 }); for (let k = 0; k < 60; k++) wild.step();
  assert.equal(BEGIN.line.ask(wild)[0].says, 'far too much');
});
