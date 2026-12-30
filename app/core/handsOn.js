// The hands-on labs: things that are done to data or to a model, with a result that is worked out, not
// picked from answers. Everything here is plain arithmetic, so that it can be tested.
//   fix    a table is cleaned by hand: the learner finds what is wrong, corrects a value or removes a row
//   line   a line is moved between two groups of dots until it parts them, and then meets new dots
//   tune   a learning rate is set, and a real descent shows whether it crawls, arrives or explodes

// ---- fix. A row of the table is { cells, bin, why, at }: `bin` is 0 to keep it, 1 to correct the value in
// column `at` (to `to`), 2 to remove the row. What the learner did is { row: { act: 'fix', col, value } } or
// { row: { act: 'remove' } }. A row that was not touched was kept.
const KEEP = 0, FIX = 1, REMOVE = 2;
// The table as it stands after what was done: [{ cells, gone, changed }], `changed` the column corrected.
function cleaned(task, acts = {}) {
  return task.cards.map((card, row) => {
    const did = acts[row], cells = card.cells.slice();
    // what the learner wrote stands there now, whether it is right or not
    if (did && did.act === 'fix') cells[did.col] = did.value;
    return { cells, gone: !!did && did.act === 'remove', changed: did && did.act === 'fix' ? did.col : null };
  });
}
// Whether what was written into a row is a right value for it: the one of the record, or another that is as
// good (`also`). Numbers are compared as numbers, so 150.0 is 150. Capital letters count, as they do for
// a computer.
const same = (a, b) => a === b || (a !== '' && b !== '' && Number.isFinite(Number(a)) && Number(a) === Number(b));
const rightValue = (card, value) => [card.to, ...(card.also || [])].some((good) => same(good, value));
// A value as it is shown: with its unit, where that is not the one of the column. The learner has to see it
// before correcting it. What was written in its place is in the unit of the column.
const shownValue = (card, col, value) => (value === '' ? '(empty)' : card.unit && col === card.at && value === card.cells[col] ? `${value} (${card.unit})` : value.replace(/ $/, '␣'));
// How much room each column gets, against the others: enough for its longest word, so that no date and no
// word breaks in two, and more for a column of long texts, which may go on in a second line.
const columnWidths = (task) => task.columns.map((name, k) => {
  const texts = [name, ...task.cards.map((card) => shownValue(card, k, card.cells[k])), ...task.cards.filter((card) => card.at === k).map((card) => card.to)];
  return 1 + Math.max(4, ...texts.flatMap((text) => text.split(' ')).map((word) => word.length), Math.min(14, Math.max(...texts.map((text) => text.length))) * 0.9);
});
// Whether a column holds numbers only, so that it can be filled in with the number keys.
const isNumeric = (task, col) => task.cards.every((card) => /^-?[\d.]*$/.test(card.cells[col]));
// How well it was cleaned: every row that needed something counts once, and is right when exactly that
// was done, with the right value where one was written. Touching a row that was fine takes one right one away again. `notes` say it row by row.
function fixScore(task, acts = {}) {
  const notes = [];
  let right = 0, wrong = 0;
  // the table is not on the screen of the result: a row is named by its first value, and by the one that was wrong
  const nameOf = (card, row) => `Row ${row + 1} (${[card.cells[0], ...(card.bin === FIX && card.at > 0 ? [`${task.columns[card.at]}: ${shownValue(card, card.at, card.cells[card.at])}`] : [])].join(', ')})`;
  task.cards.forEach((card, row) => {
    const did = acts[row];
    if (card.bin === KEEP) { if (did) { wrong++; notes.push({ row, ok: false, text: `${nameOf(card, row)} was fine. ${card.why}` }); } return; }
    const ok = !!did && (card.bin === REMOVE ? did.act === 'remove' : did.act === 'fix' && did.col === card.at && rightValue(card, did.value));
    if (ok) right++;
    notes.push({ row, ok, text: `${nameOf(card, row)}: ${ok ? '' : !did ? 'missed. ' : card.bin === REMOVE ? 'this row had to go. ' : did.act === 'remove' ? 'this could be corrected. ' : did.col !== card.at ? 'another value was wrong. ' : `you wrote "${did.value}", and "${card.to}" is right. `}${card.why}` });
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

// ---- pairs. Things that belong together are joined: `misses` are the numbers of the pairs that were
// joined wrongly at least once in this run. The missed pairs can be joined again in another one.
const pairsScore = (count, misses) => ({ right: count - new Set(misses).size, of: count });

// ---- build. Something is put together from parts, `slots` of them. Each part is { text, good, why }.
// What counts is how many of the chosen parts belong.
function buildScore(task, chosen) {
  const right = chosen.filter((k) => task.parts[k].good).length;
  const notes = task.parts.map((part, k) => ({ k, part })).filter(({ k, part }) => chosen.includes(k) || part.good)
    .map(({ k, part }) => ({ row: k, ok: chosen.includes(k) && part.good, text: `${chosen.includes(k) ? (part.good ? '' : 'Not this one: ') : 'Left out: '}"${part.text}". ${part.why}` }));
  return { right, of: task.slots, notes };
}
// What comes back for what was built: the best answer when every part belongs, a middling one for half and more.
const replyOf = (task, right) => task.replies[right >= task.slots ? 2 : right * 2 >= task.slots ? 1 : 0];

// ---- teach. The learner labels sentences, and a small model is trained on those labels: it counts how
// often each word comes with each label. Then it is tried on sentences it has not seen.
const wordsOf = (text) => text.toLowerCase().match(/[a-z']+/g) || [];
function trainWords(examples, labels = 2) {
  const counts = Array.from({ length: labels }, () => ({})), totals = Array(labels).fill(0), seen = Array(labels).fill(0);
  for (const { text, label } of examples) { seen[label]++; for (const word of wordsOf(text)) { counts[label][word] = (counts[label][word] || 0) + 1; totals[label]++; } }
  return { counts, totals, seen };
}
// The label the model gives a sentence: the one whose words it has seen there most, weighed against how
// many words it knows of each label. Words it never saw count a little for every label. With nothing
// learned it says the first label.
function predictWords(model, text) {
  const size = new Set(model.counts.flatMap((c) => Object.keys(c))).size + 1;
  let best = 0, top = -Infinity;
  model.counts.forEach((count, label) => {
    if (!model.seen[label]) return;
    let score = Math.log(model.seen[label]);
    for (const word of wordsOf(text)) score += Math.log(((count[word] || 0) + 1) / (model.totals[label] + size));
    if (score > top) { top = score; best = label; }
  });
  return best;
}
// `given` are the labels the learner gave, one for each item (undefined where none was given).
function teachScore(task, given) {
  const taught = task.items.map((item, k) => ({ text: item.text, label: given[k] })).filter((e) => e.label !== undefined);
  const model = trainWords(taught, task.groups.length);
  const right = task.test.filter((item) => predictWords(model, item.text) === item.label).length;
  const notes = task.items.map((item, k) => ({ row: k, ok: given[k] === item.label, text: `"${item.text}" is ${task.groups[item.label].toLowerCase()}${given[k] === undefined ? ', and you gave it no label' : given[k] === item.label ? '' : `, and you called it ${task.groups[given[k]].toLowerCase()}`}.` })).filter((note) => !note.ok);
  return { right, of: task.test.length, notes, taught: taught.length, labelled: task.items.filter((item, k) => given[k] === item.label).length };
}

// ---- balance. A model learns from ten examples, some from each of two groups of people, and is then
// tried on both groups. It is the simplest model there is: it answers like the nearest example it knows.
// A dot is [x, y, answer]. With `fromB` examples of group B, the rest are of group A.
const nearest = (known, dot) => known.reduce((best, k) => ((k[0] - dot[0]) ** 2 + (k[1] - dot[1]) ** 2 < (best[0] - dot[0]) ** 2 + (best[1] - dot[1]) ** 2 ? k : best))[2];
function balanceScore(task, fromB) {
  const known = [...task.a.slice(0, task.budget - fromB), ...task.b.slice(0, fromB)];
  const got = (test) => test.filter((dot) => nearest(known, dot) === dot[2]).length;
  const a = got(task.testA), b = got(task.testB);
  // a model is as fair as it is to the group it serves worst
  return { right: Math.min(a, b), of: task.testA.length, a, b };
}

// ---- gate. A model has given scores from 0 to 1, to cases where yes is right (`yes`) and to others (`no`). The
// learner sets the threshold: a score above it is a yes. `limit` is the largest share of false yes that is allowed.
const GATES = 21, gateOf = (step) => Math.round(step * 5) / 100;
const gateRates = ({ yes, no }, gate) => {
  const wrong = no.filter((s) => s > gate).length, missed = yes.filter((s) => s <= gate).length;
  return { wrong, missed, fpr: wrong / no.length, fnr: missed / yes.length };
};
// Ten points for the threshold that keeps the limit and misses the least, one less for each miss more than that,
// and at most three where the limit is broken.
function gateScore(task, step) {
  const all = Array.from({ length: GATES }, (_, k) => gateRates(task, gateOf(k))), least = Math.min(...all.filter((r) => r.fpr <= task.limit).map((r) => r.missed)), now = all[step];
  return { right: now.fpr > task.limit ? Math.max(0, 3 - Math.floor(now.fpr / task.limit - 1)) : Math.max(4, 10 - (now.missed - least)), of: 10 };
}

// ---- read. A graph is touched to find a place in it. `asks` are { ask, from, to, why }: the place is right between
// `from` and `to` on the axis along the bottom. A graph has the same `xs` for all its lines.
const placeRight = (ask, x) => x >= ask.from && x <= ask.to;
const readScore = (task, places) => ({ right: task.asks.filter((ask, k) => placeRight(ask, places[k])).length, of: task.asks.length });
// The place among `xs` that lies nearest to a touch.
const nearestOf = (xs, x) => xs.reduce((best, v, k) => (Math.abs(v - x) < Math.abs(xs[best] - x) ? k : best), 0);

// ---- order. Steps are put in order by moving them, and then the whole order is looked at. `order` holds the
// numbers of the steps as they lie, and 0, 1, 2 ... is right.
function moved(order, from, to) {
  const out = order.slice();
  out.splice(to, 0, ...out.splice(from, 1));
  return out;
}
// The most steps that already follow each other rightly: the others would have to be moved. So one step
// in a wrong place costs one, although it shifts all those after it. Where there is a choice, steps
// that lie at their own place are taken.
function following(order) {
  const best = order.map((item, k) => ({ size: 1, own: item === k ? 1 : 0, items: [item] }));
  const more = (a, b) => a.size > b.size || (a.size === b.size && a.own > b.own);
  order.forEach((item, k) => {
    for (let j = 0; j < k; j++) if (order[j] < item) { const way = { size: best[j].size + 1, own: best[j].own + (item === k ? 1 : 0), items: [...best[j].items, item] }; if (more(way, best[k])) best[k] = way; }
  });
  return best.reduce((a, b) => (more(b, a) ? b : a)).items;
}
function orderScore(task, order) {
  const fine = following(order);
  const notes = task.steps.map((text, item) => {
    const ok = fine.includes(item), at = order.indexOf(item);
    return { row: item, ok, text: `Step ${item + 1}: ${text}.${ok ? '' : at > item ? ` You had it too late, at ${at + 1}.` : at < item ? ` You had it too early, at ${at + 1}.` : ' The steps around it were not in order.'}` };
  });
  return { right: fine.length, of: task.steps.length, notes };
}

module.exports = { nearestOf, placeRight, readScore, GATES, gateOf, gateRates, gateScore, following, moved, orderScore, balanceScore, buildScore, pairsScore, predictWords, replyOf, teachScore, trainWords, FIX, GOAL, HEIGHTS, KEEP, RATES, REMOVE, START, TILTS, above, cleaned, columnWidths, descend, fitError, fixScore, heightOf, isNumeric, lineRight, shownValue, tiltOf, tuneScore, verdictOf };
