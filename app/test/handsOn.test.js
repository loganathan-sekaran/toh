const test = require('node:test');
const assert = require('node:assert/strict');
const { LABS } = require('../labs');
const { isNumeric, balanceScore, buildScore, pairsScore, predictWords, replyOf, teachScore, trainWords, GOAL, HEIGHTS, RATES, START, TILTS, above, cleaned, descend, fitError, fixScore, heightOf, lineRight, shownValue, following, moved, orderScore, tiltOf, tuneScore, verdictOf } = require('../core/handsOn');

const pupils = LABS.cleaning.tasks[0];
// what a careful learner does with a table: corrects what can be corrected, removes what cannot be used
const perfect = (task) => Object.fromEntries(task.cards.map((card, row) => [row, card.bin === 1 ? { act: 'fix', col: card.at, value: card.to } : card.bin === 2 ? { act: 'remove' } : null]).filter(([, act]) => act));

test('a table cleaned by hand: exactly what each row needed counts, and touching a good row costs', () => {
  assert.equal(pupils.kind, 'fix');
  let score = fixScore(pupils, perfect(pupils));
  assert.deepEqual([score.right, score.of], [6, 6]);
  assert.ok(score.notes.every((note) => note.ok));
  // nothing done: everything is missed, and each note says why
  score = fixScore(pupils, {});
  assert.deepEqual([score.right, score.of], [0, 6]);
  assert.equal(score.notes.length, 6);
  assert.ok(score.notes.every((note) => /missed\. /.test(note.text)));
  // the wrong thing done to a faulty row: removed what could be corrected, corrected what had to go, or the wrong value
  score = fixScore(pupils, { 1: { act: 'remove' }, 2: { act: 'fix', col: 2, value: '140' }, 4: { act: 'fix', col: 0, value: 'Karthi' } });
  assert.equal(score.right, 0);
  assert.match(score.notes.find((n) => n.row === 1).text, /this could be corrected/);
  assert.match(score.notes.find((n) => n.row === 2).text, /this row had to go/);
  assert.match(score.notes.find((n) => n.row === 4).text, /another value was wrong/);
  // a good row touched takes one right one away, and never below nothing
  score = fixScore(pupils, { ...perfect(pupils), 0: { act: 'remove' } });
  assert.deepEqual([score.right, score.found, score.spoiled], [5, 6, 1]);
  assert.match(score.notes.find((n) => n.row === 0).text, /Row 1 \(Asha\) was fine/);
  assert.equal(fixScore(pupils, { 0: { act: 'remove' }, 6: { act: 'remove' }, 8: { act: 'remove' } }).right, 0);
});

test('the cleaned table shows the right value where a value was corrected, and marks what was removed', () => {
  const rows = cleaned(pupils, perfect(pupils));
  assert.equal(rows[1].cells[2], '150');
  assert.equal(rows[4].cells[1], '12');
  assert.equal(rows[5].cells[3], 'girl');
  assert.equal(rows[2].gone, true);
  assert.equal(rows[0].gone, false);
  // what was written stands there, right or wrong, and in any column
  const wrong = cleaned(pupils, { 0: { act: 'fix', col: 1, value: '99' }, 1: { act: 'fix', col: 2, value: '15' } });
  assert.equal(wrong[0].cells[1], '99');
  assert.equal(wrong[0].changed, 1);
  assert.equal(wrong[1].cells[2], '15');
  assert.deepEqual(cleaned(pupils).map((r) => r.cells), pupils.cards.map((c) => c.cells));
});

test('a model fitted to the dirty table is far off, and fitted to the cleaned one it is close', () => {
  const { x, y, truth } = pupils.model;
  const before = fitError(cleaned(pupils, {}), x, y, truth), after = fitError(cleaned(pupils, perfect(pupils)), x, y, truth);
  assert.ok(before > 20, `before ${before}`);
  assert.ok(after < 8, `after ${after}`);
  // too little to draw a line through
  assert.equal(fitError([{ cells: ['a', '1', '2'] }], 1, 2, truth), null);
  assert.equal(fitError([{ cells: ['a', '1', '2'] }, { cells: ['b', '1', '5'] }], 1, 2, truth), null);
  assert.equal(fitError([{ cells: ['a', '', '2'] }, { cells: ['b', 'x', '5'] }, { cells: ['c', '3', '5'], gone: true }], 1, 2, truth), null);
});

test('a line parts the dots: what is above it is one group, what is below the other', () => {
  assert.equal(above({ x: 0.5, y: 0.8 }, 0, 0.5), true);
  assert.equal(above({ x: 0.5, y: 0.2 }, 0, 0.5), false);
  assert.equal(above({ x: 0.9, y: 0.6 }, 45, 0.5), false); // the line has risen to 0.9 there
  assert.equal(tiltOf(0), -60); assert.equal(tiltOf(TILTS - 1), 60); assert.equal(tiltOf(12), 0);
  assert.equal(heightOf(0), 0.1); assert.equal(heightOf(HEIGHTS - 1), 0.9); assert.equal(heightOf(8), 0.5);
  for (const lesson of ['basics', 'rules']) {
    const lab = LABS[lesson].tasks[0];
    assert.equal(lab.kind, 'line');
    // the line as it lies at first is not good enough, and some line on the sliders parts nearly all the dots
    let best = 0, at = null;
    for (let t = 0; t < TILTS; t++) for (let h = 0; h < HEIGHTS; h++) { const got = lineRight(lab.train, tiltOf(t), heightOf(h)); if (got > best) { best = got; at = [t, h]; } }
    assert.ok(best >= lab.train.length - 1, `${lesson}: best ${best}`);
    assert.ok(lineRight(lab.train, tiltOf(START.tilt), heightOf(START.height)) <= lab.train.length - 3, lesson);
    // and that line is good on the new dots too, though not always perfect
    assert.ok(lineRight(lab.test, tiltOf(at[0]), heightOf(at[1])) >= lab.test.length - 3, lesson);
    assert.ok(lab.train.every((d) => d.x >= 0 && d.x <= 1 && d.y >= 0 && d.y <= 1 && (d.group === 0 || d.group === 1)));
  }
});

test('a learning rate crawls, arrives or explodes, and the sooner it arrives the better', () => {
  assert.equal(descend(0.5).length, 20);
  assert.deepEqual(verdictOf(descend(0.5)), { reached: 1, kind: 'arrives' }); // one step lands exactly
  assert.equal(verdictOf(descend(0.02)).kind, 'crawls');
  assert.equal(verdictOf(descend(0.02)).reached, null);
  assert.equal(verdictOf(descend(1.1)).kind, 'explodes');
  assert.ok(descend(1.1)[19] > descend(1.1)[0]);
  assert.ok(descend(3)[19] <= 1e6); // cut off, not without end
  assert.ok(descend(0.3)[19] < GOAL);
  assert.deepEqual(tuneScore(descend(0.5)), { right: 10, of: 10 });
  assert.equal(tuneScore(descend(0.3)).right, 8);
  assert.equal(tuneScore(descend(0.2)).right, 6);
  assert.equal(tuneScore(descend(0.1)).right, 4);
  assert.equal(tuneScore(descend(0.02)).right, 2);
  assert.equal(tuneScore(descend(1.1)).right, 0);
  // the slider offers all three kinds
  const kinds = new Set(RATES.map((rate) => verdictOf(descend(rate)).kind));
  assert.deepEqual([...kinds].sort(), ['arrives', 'crawls', 'explodes']);
});

test('pairs: only a pair that was joined right at the first try counts', () => {
  assert.deepEqual(pairsScore(6, []), { right: 6, of: 6 });
  assert.deepEqual(pairsScore(6, [2, 2, 4]), { right: 4, of: 6 }); // two wrong tries for one pair are one miss
});

test('building from parts: the parts that belong count, and what comes back depends on them', () => {
  for (const lesson of ['prompts', 'project']) {
    const task = LABS[lesson].tasks[0], good = task.parts.map((p, k) => (p.good ? k : -1)).filter((k) => k >= 0), bad = task.parts.map((p, k) => (p.good ? -1 : k)).filter((k) => k >= 0);
    assert.equal(task.kind, 'build');
    assert.equal(good.length, task.slots, `${lesson}: as many parts belong as there are places`);
    assert.ok(bad.length >= 3);
    assert.equal(task.replies.length, 3);
    const all = buildScore(task, good);
    assert.deepEqual([all.right, all.of], [task.slots, task.slots]);
    assert.ok(all.notes.every((note) => note.ok));
    assert.equal(replyOf(task, all.right), task.replies[2]);
    const none = buildScore(task, bad.slice(0, task.slots));
    assert.equal(none.right, 0);
    assert.equal(replyOf(task, 0), task.replies[0]);
    assert.equal(replyOf(task, Math.ceil(task.slots / 2)), task.replies[1]);
    // the notes say what was wrongly taken and what was left out
    const mixed = buildScore(task, [...good.slice(0, task.slots - 1), bad[0]]);
    assert.equal(mixed.right, task.slots - 1);
    assert.equal(mixed.notes.filter((note) => /^Not this one: /.test(note.text)).length, 1);
    assert.equal(mixed.notes.filter((note) => /^Left out: /.test(note.text)).length, 1);
  }
});

test('a model taught with labels learns what the labels say, right or wrong', () => {
  const task = LABS.data.tasks[0];
  assert.equal(task.kind, 'teach');
  const right = task.items.map((item) => item.label);
  assert.deepEqual([teachScore(task, right).right, teachScore(task, right).of], [6, 6]);
  assert.equal(teachScore(task, right).notes.length, 0);
  // every label the wrong way round: it learns exactly that
  const wrong = teachScore(task, right.map((label) => 1 - label));
  assert.equal(wrong.right, 0);
  assert.equal(wrong.labelled, 0);
  assert.equal(wrong.notes.length, task.items.length);
  assert.match(wrong.notes[0].text, /and you called it/);
  // nothing labelled: it knows nothing and says the first label for everything
  const none = teachScore(task, []);
  assert.equal(none.taught, 0);
  assert.equal(none.right, task.test.filter((item) => item.label === 0).length);
  assert.match(none.notes[0].text, /you gave it no label/);
  // a few wrong labels make it worse than all right ones
  const some = right.map((label, k) => (k % 2 ? label : 1 - label));
  assert.ok(teachScore(task, some).right < 6);
  // the model itself
  const model = trainWords([{ text: 'great phone', label: 1 }, { text: 'bad phone', label: 0 }]);
  assert.equal(predictWords(model, 'A great one!'), 1);
  assert.equal(predictWords(model, 'so BAD'), 0);
  assert.equal(predictWords(trainWords([]), 'anything'), 0);
});

test('a mix of examples from two groups: the model is as fair as it is to the group it serves worst', () => {
  const task = LABS.trust.tasks[0];
  assert.equal(task.kind, 'balance');
  assert.deepEqual(balanceScore(task, 0), { right: 0, of: 10, a: 10, b: 0 });
  assert.deepEqual(balanceScore(task, 10), { right: 0, of: 10, a: 0, b: 10 });
  assert.deepEqual(balanceScore(task, 5), { right: 10, of: 10, a: 10, b: 10 });
  // a single example of a group is not enough for it
  assert.ok(balanceScore(task, 1).b < 10 && balanceScore(task, 9).a < 10);
  for (let n = 0; n <= 10; n++) { const s = balanceScore(task, n); assert.equal(s.right, Math.min(s.a, s.b)); }
  assert.equal(task.a.length, 10); assert.equal(task.b.length, 10);
});

test('a written value counts when it is right: as a number, or another value that is as good, but not in other letters', () => {
  const one = (row, col, value, task = pupils) => fixScore(task, { [row]: { act: 'fix', col, value } });
  assert.equal(one(1, 2, '150').right, 1);
  assert.equal(one(1, 2, '150.0').right, 1);
  assert.equal(one(1, 2, '15').right, 0);
  assert.match(one(1, 2, '15').notes.find((n) => n.row === 1).text, /you wrote "15", and "150" is right/);
  assert.equal(one(1, 2, '').right, 0);
  // an age of 112 could be a slip for 11 as well: the register, which is shown with the table, says 12
  assert.equal(one(4, 1, '12').right, 1);
  assert.equal(one(4, 1, '11').right, 0);
  assert.equal(one(4, 1, '21').right, 0);
  // capital letters count, as they do for a computer
  assert.equal(one(5, 3, 'girl').right, 1);
  assert.equal(one(5, 3, 'GIRL').right, 0);
  // a made-up value for a row that has to go does not save it
  assert.match(one(2, 2, '140').notes.find((n) => n.row === 2).text, /this row had to go/);
  // which columns are filled in with the number keys
  assert.deepEqual([0, 1, 2, 3].map((col) => isNumeric(pupils, col)), [false, true, true, false]);
});

test('the columns of a table have room for their longest word on a narrow phone, so that nothing breaks in two', () => {
  const { columnWidths } = require('../core/handsOn');
  const ROOM = 360 - 32 - 15 - 8 - 24, LETTER = 7.4; // what a phone 360 wide leaves for the columns, and a letter of the table at its widest
  for (const table of LABS.cleaning.tasks.filter((t) => t.kind === 'fix')) {
    const widths = columnWidths(table), all = widths.reduce((a, b) => a + b, 0);
    table.columns.forEach((name, k) => {
      const longest = Math.max(...table.cards.flatMap((card) => [card.cells[k], card.at === k ? card.to : '']).flatMap((t) => t.split(' ')).map((w) => w.length));
      assert.ok((widths[k] / all) * ROOM >= longest * LETTER, `${table.title}, ${name}: ${((widths[k] / all) * ROOM).toFixed(0)} for ${longest} letters`);
    });
  }
});

test('a value in another unit is shown with that unit, and what is written in its place is not', () => {
  const card = pupils.cards[1];
  assert.equal(shownValue(card, 2, '1.50'), '1.50 (m)');
  assert.equal(shownValue(card, 2, '150'), '150');
  assert.equal(shownValue(card, 1, '12'), '12');
  assert.equal(shownValue(pupils.cards[2], 2, ''), '(empty)');
  assert.equal(shownValue({ cells: ['Orange '], bin: 1, at: 0, to: 'orange' }, 0, 'Orange '), 'Orange␣');
});

test('everything needed to put a table right is shown with it, before the result', () => {
  const tables = Object.values(LABS).flatMap((lab) => lab.tasks).filter((task) => task.kind === 'fix');
  for (const task of tables) {
    assert.ok(task.facts && task.facts.length > 0 && task.facts.length <= 6, task.title);
    for (const fact of task.facts) assert.ok(fact.length <= 130, fact);
    const facts = task.facts.join(' ');
    task.cards.forEach((card, row) => {
      if (card.bin !== 1) return;
      // the right value stands in another row or in the facts, or the unit is shown and the facts say how to convert it
      const seen = [facts, ...task.cards.filter((_, k) => k !== row).flatMap((other) => other.cells)].some((text) => text.toLowerCase().includes(card.to.toLowerCase()));
      assert.ok(card.unit ? facts.includes(card.unit) : seen || card.cells.some((cell) => cell.includes(card.to)), `${task.title}, row ${row + 1}: ${card.to}`);
      // a reason that speaks of another unit or of a register must not be the first to do so
      if (/metres|Fahrenheit/.test(card.why)) assert.ok(card.unit, card.why);
      if (/register|record/.test(card.why)) assert.match(facts, /register|record/);
    });
  }
  // a value that differs only in its capital letters or spaces is right for a reader: it has to be said that a computer sees another one
  for (const task of tables) if (task.cards.some((card) => card.bin === 1 && card.to.toLowerCase() === card.cells[card.at].trim().toLowerCase())) assert.match(task.facts.join(' '), /To a computer/, task.title);
  // two rows for the same day and town have to be the same row twice, or nobody could tell which one is right
  const weather = tables.find((task) => task.title === 'Weather records'), spots = weather.cards.filter((card) => card.bin !== 2).map((card) => { const cells = card.cells.slice(); if (card.bin === 1) cells[card.at] = card.to; return `${cells[0]} ${cells[1]}`; });
  assert.equal(new Set(spots).size, spots.length);
});

test('the result names the value it speaks of, because the table is not in view there', () => {
  const texts = fixScore(pupils, {}).notes.map((n) => n.text);
  assert.ok(texts.includes('Row 6 (Divya, Sex: Girl): missed. It has a capital G, and the other rows say girl. A computer would count Girl and girl as two different groups.'));
  assert.ok(texts.some((text) => text.startsWith('Row 2 (Ravi, Height (cm): 1.50 (m)): missed.')));
  assert.ok(texts.some((text) => text.startsWith('Row 3 (Meena): missed.')));
  // where the first value is the wrong one, it is named once
  const weather = LABS.cleaning.tasks.find((task) => task.title === 'Weather records');
  assert.ok(fixScore(weather, {}).notes.some((n) => n.text.startsWith('Row 2 (01/03/2024): missed.')));
});

test('steps in order: one is moved among the others, and the whole order is scored at once', () => {
  assert.deepEqual(moved([0, 1, 2, 3], 0, 2), [1, 2, 0, 3]);
  assert.deepEqual(moved([0, 1, 2, 3], 3, 0), [3, 0, 1, 2]);
  assert.deepEqual(moved([0, 1, 2], 1, 1), [0, 1, 2]);
  const task = LABS.project.tasks[1], right = task.steps.map((_, k) => k), n = right.length;
  const all = orderScore(task, right);
  assert.equal(all.right, n); assert.equal(all.of, n);
  assert.ok(all.notes.every((note) => note.ok));
  // one step in a wrong place costs one, although every step after it lies one place off
  const last = orderScore(task, moved(right, 0, n - 1));
  assert.equal(last.right, n - 1);
  assert.deepEqual(last.notes.filter((note) => !note.ok), [{ row: 0, ok: false, text: `Step 1: ${task.steps[0]}. You had it too late, at ${n}.` }]);
  assert.match(orderScore(task, moved(right, n - 1, 0)).notes[n - 1].text, /You had it too early, at 1\.$/);
  // backwards, only one can stay, and that is the one at its own place
  assert.equal(orderScore(task, right.slice().reverse()).right, 1);
  assert.deepEqual(following([2, 1, 0]), [1]);
  assert.match(orderScore({ steps: ['a', 'b', 'c', 'd', 'e'] }, [3, 4, 2, 0, 1]).notes[2].text, /The steps around it were not in order\.$/);
  // the notes give the right order, step by step
  assert.deepEqual(last.notes.map((note) => note.row), right);
});

test('a threshold: above it is a yes, the limit comes first, and then the misses count', () => {
  const { gateOf, gateRates, gateScore } = require('../core/handsOn');
  const task = { limit: 0.1, no: [0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.62], yes: [0.3, 0.55, 0.57, 0.63, 0.7, 0.9] };
  assert.deepEqual([gateOf(0), gateOf(1), gateOf(10), gateOf(20)], [0, 0.05, 0.5, 1]);
  assert.deepEqual(gateRates(task, 0.5), { wrong: 1, missed: 1, fpr: 0.1, fnr: 1 / 6 }); // a score right at it is no yes
  assert.equal(gateScore(task, 10).right, 10); // the limit is kept, and nothing is missed that need not be
  assert.equal(gateScore(task, 12).right, 8); // two more misses than needed
  assert.equal(gateScore(task, 20).right, 5); // it says no to everything
  assert.equal(gateScore(task, 8).right, 0); // six false alarms of ten
  assert.ok(gateScore({ ...task, no: [...task.no.slice(0, 9), 0.7, 0.8] }, 12).right <= 3); // a broken limit never passes
});
