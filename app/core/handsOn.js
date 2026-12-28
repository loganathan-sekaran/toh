// The hands-on labs: things that are done to data or to a model, with a result that is worked out, not
// picked from answers. Everything here is plain arithmetic, so that it can be tested.
//   fix    a table is cleaned by hand: the learner finds what is wrong, corrects a value or removes a row
//   line   a line is moved between two groups of dots until it parts them, and then meets new dots
//   tune   a learning rate is set, and a real descent shows whether it crawls, arrives or explodes

// ---- fix. A row of the table is { cells, bin, why, at }: `bin` is 0 to keep it, 1 to correct the value in
// column `at` (to `to`), 2 to remove the row. What the learner did is { row: { act: 'fix', col } } or
// { row: { act: 'remove' } }. A row that was not touched was kept.
const KEEP = 0, FIX = 1, REMOVE = 2;
// The table as it stands after what was done: [{ cells, gone, changed }], `changed` the column corrected.
function cleaned(task, acts = {}) {
  return task.cards.map((card, row) => {
    const did = acts[row], cells = card.cells.slice();
    // a correction puts the right value there, where there is one to put
    if (did && did.act === 'fix' && card.bin === FIX && did.col === card.at) cells[card.at] = card.to;
    return { cells, gone: !!did && did.act === 'remove', changed: did && did.act === 'fix' ? did.col : null };
  });
}
// How well it was cleaned: every row that needed something counts once, and is right when exactly that
// was done. Touching a row that was fine takes one right one away again. `notes` say it row by row.
function fixScore(task, acts = {}) {
  const notes = [];
  let right = 0, wrong = 0;
  task.cards.forEach((card, row) => {
    const did = acts[row];
    if (card.bin === KEEP) { if (did) { wrong++; notes.push({ row, ok: false, text: `Row ${row + 1} was fine. ${card.why}` }); } return; }
    const ok = !!did && (card.bin === REMOVE ? did.act === 'remove' : did.act === 'fix' && did.col === card.at);
    if (ok) right++;
    notes.push({ row, ok, text: `Row ${row + 1}: ${ok ? '' : !did ? 'missed. ' : card.bin === REMOVE ? 'this row had to go. ' : did.act === 'remove' ? 'this could be corrected. ' : 'another value was wrong. '}${card.why}` });
  });
  const of = task.cards.filter((card) => card.bin !== KEEP).length;
  return { right: Math.max(0, right - wrong), of, notes, found: right, spoiled: wrong };
}
// What a model learns from the table: a straight line through column `y` against column `x`, by least
// squares, and how far it is off, on average, for the `truth` ([x, y] pairs that are known to be right).
// Rows without two numbers are left out, as a program would have to. Null when no line can be drawn.
function fitError(rows, x, y, truth) {
  const kept = rows.filter((r) => !r.gone && r.cells[x] !== '' && r.cells[y] !== '').map((r) => [Number(r.cells[x]), Number(r.cells[y])]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
  const n = kept.length;
  if (n < 2) return null;
  const mx = kept.reduce((s, p) => s + p[0], 0) / n, my = kept.reduce((s, p) => s + p[1], 0) / n;
  const sxx = kept.reduce((s, p) => s + (p[0] - mx) ** 2, 0);
  if (sxx === 0) return null;
  const slope = kept.reduce((s, p) => s + (p[0] - mx) * (p[1] - my), 0) / sxx, start = my - slope * mx;
  return truth.reduce((s, [a, b]) => s + Math.abs(start + slope * a - b), 0) / truth.length;
}

// ---- line. Dots are { x, y, group } with x and y from 0 to 1 and group 0 or 1. The line goes through
// (0.5, `height`) and is tilted by `tilt` degrees. A dot above the line is called group 1.
const above = (dot, tilt, height) => dot.y > height + Math.tan((tilt * Math.PI) / 180) * (dot.x - 0.5);
const lineRight = (dots, tilt, height) => dots.filter((dot) => (above(dot, tilt, height) ? 1 : 0) === dot.group).length;
// The line by its steps on the two sliders: tilt from -60 to 60 degrees in 5s, height from 0.1 to 0.9 in 0.05s.
const TILTS = 25, HEIGHTS = 17;
const tiltOf = (step) => -60 + 5 * step, heightOf = (step) => Math.round((0.1 + 0.05 * step) * 100) / 100;
// Where the line lies before it is moved: steep and too high, so that there is something to do.
const START = { tilt: 21, height: 13 };

// ---- tune. Walking downhill on (w - 3) squared from w = 0, with the learning rate `rate`: the loss after
// each of `steps` steps. A loss that grows beyond all bounds is cut off at `TOP`.
const TOP = 1e6;
function descend(rate, steps = 20) {
  let w = 0;
  const out = [];
  for (let k = 0; k < steps; k++) { w -= rate * 2 * (w - 3); out.push(Math.min(TOP, (w - 3) ** 2)); }
  return out;
}
// The rates of the slider: 0.02 to 1.1, finer where it matters.
const RATES = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1];
const GOAL = 0.01;
// What a rate does, and after how many steps the loss is under the goal (or null).
function verdictOf(losses) {
  const reached = losses.findIndex((v) => v < GOAL), last = losses[losses.length - 1];
  return { reached: reached < 0 ? null : reached + 1, kind: last > losses[0] && last > 9 ? 'explodes' : reached >= 0 ? 'arrives' : 'crawls' };
}
// A lab of ten points: the sooner the goal is reached, the more.
const tuneScore = (losses) => { const { reached } = verdictOf(losses); return { right: reached === null ? (verdictOf(losses).kind === 'explodes' ? 0 : 2) : reached <= 2 ? 10 : reached <= 5 ? 8 : reached <= 10 ? 6 : 4, of: 10 }; };

module.exports = { FIX, GOAL, HEIGHTS, KEEP, RATES, REMOVE, START, TILTS, above, cleaned, descend, fitError, fixScore, heightOf, lineRight, tiltOf, tuneScore, verdictOf };
