const test = require('node:test');
const assert = require('node:assert/strict');
const { LABS } = require('../labs');
const { GOAL, HEIGHTS, RATES, START, TILTS, above, cleaned, descend, fitError, fixScore, heightOf, lineRight, tiltOf, tuneScore, verdictOf } = require('../core/handsOn');

const pupils = LABS.cleaning.tasks[0];
// what a careful learner does with a table: corrects what can be corrected, removes what cannot be used
const perfect = (task) => Object.fromEntries(task.cards.map((card, row) => [row, card.bin === 1 ? { act: 'fix', col: card.at } : card.bin === 2 ? { act: 'remove' } : null]).filter(([, act]) => act));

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
  score = fixScore(pupils, { 1: { act: 'remove' }, 2: { act: 'fix', col: 2 }, 4: { act: 'fix', col: 0 } });
  assert.equal(score.right, 0);
  assert.match(score.notes.find((n) => n.row === 1).text, /this could be corrected/);
  assert.match(score.notes.find((n) => n.row === 2).text, /this row had to go/);
  assert.match(score.notes.find((n) => n.row === 4).text, /another value was wrong/);
  // a good row touched takes one right one away, and never below nothing
  score = fixScore(pupils, { ...perfect(pupils), 0: { act: 'remove' } });
  assert.deepEqual([score.right, score.found, score.spoiled], [5, 6, 1]);
  assert.match(score.notes.find((n) => n.row === 0).text, /Row 1 was fine/);
  assert.equal(fixScore(pupils, { 0: { act: 'remove' }, 6: { act: 'remove' }, 8: { act: 'remove' } }).right, 0);
});

test('the cleaned table shows the right value where a value was corrected, and marks what was removed', () => {
  const rows = cleaned(pupils, perfect(pupils));
  assert.equal(rows[1].cells[2], '150');
  assert.equal(rows[4].cells[1], '12');
  assert.equal(rows[5].cells[3], 'girl');
  assert.equal(rows[2].gone, true);
  assert.equal(rows[0].gone, false);
  // a correction in the wrong place changes nothing, but is marked as done
  const wrong = cleaned(pupils, { 0: { act: 'fix', col: 1 } });
  assert.deepEqual(wrong[0].cells, pupils.cards[0].cells);
  assert.equal(wrong[0].changed, 1);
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
