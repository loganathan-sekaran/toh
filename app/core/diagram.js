// Where the parts of a model stand in its drawing (see Diagram.js). The field is 340 by 190 points, and is made larger or
// smaller as a whole. `x` runs from 0 to 100 and `y` from 0 to 50. Nothing here draws, so that a test can find parts
// that lie on each other or stand out of the field.
const WIDE = 340, HIGH = 190, LETTER = 0.62;
const linesOf = (text) => String(text === undefined ? '' : text).split('\n');
const longest = (list) => Math.max(...list.map((l) => l.length));
const sizeOfText = (p) => p.size || 13;

// How large a part is, without its label. For words also how they are spread over lines.
function sizeOf(p, text = p.text) {
  const size = sizeOfText(p), lines = linesOf(text);
  if (p.kind === 'round') { const r = Math.max(p.w || 46, longest(lines) * size * LETTER + 18); return { w: r, h: r }; }
  if (p.kind === 'column') return { w: 22, h: p.h || 112 };
  if (p.kind === 'pixels' || p.kind === 'dots' || p.kind === 'picture') return { w: p.w || 58, h: p.w || 58 };
  if (p.kind === 'grid') return { w: p.w || 70, h: ((p.w || 70) * p.rows.length) / p.rows[0].length };
  if (p.kind === 'bars') { const names = longest(p.bars.map(([name]) => name)) * 7.4 + 5; return { w: names + 5 + (p.bar || 32), h: p.bars.length * 18, names }; }
  if (p.kind === 'words') {
    const list = text === undefined ? p.words : String(text).split(' '), most = p.w || 96, rows = [[]]; let at = 0;
    for (const word of list) { const w = word.length * 12 * LETTER + 14; if (at && at + w > most) { rows.push([]); at = 0; } rows[rows.length - 1].push(word); at += w; }
    return { w: Math.min(most, Math.max(...rows.map((row) => row.reduce((s, word) => s + word.length * 12 * LETTER + 14, 0)))), h: rows.length * 21, rows };
  }
  return { w: longest(lines) * size * LETTER + 18, h: lines.length * (size + 4) + 8 };
}
// The middle of a part and the room it takes together with its label. A part that would stand out of the field is moved in.
function boxOf(p, text) {
  const { w, h } = sizeOf(p, text), x = (p.x / 100) * WIDE, y = (p.y / 50) * HIGH, label = p.label ? 16 : 0, wide = Math.max(w, p.label ? p.label.length * 12 * 0.56 : 0);
  const over = p.under ? 0 : label, below = p.under ? label : 0, inside = (v, before, after, most) => Math.max(2 + before, Math.min(most - 2 - after, v));
  const cx = inside(x, wide / 2, wide / 2, WIDE), cy = inside(y, h / 2 + over, h / 2 + below, HIGH);
  return { x: cx, y: cy, w, h, left: cx - wide / 2, right: cx + wide / 2, top: cy - h / 2 - over, low: cy + h / 2 + below };
}
// Where a wire from one part to another leaves the first: at its edge.
function edgeOf(a, b, gap = 5) {
  const dx = b.x - a.x, dy = b.y - a.y, t = Math.min(dx ? (a.w / 2 + gap) / Math.abs(dx) : 9, dy ? (a.h / 2 + gap) / Math.abs(dy) : 9, 0.45);
  return [a.x + dx * t, a.y + dy * t];
}
// What is wrong with a drawing, as a list of texts.
function crowded(model) {
  const all = Object.entries(model.parts).map(([id, p]) => [id, boxOf(p)]), out = [];
  for (const [id, b] of all) if (b.left < 1 || b.right > WIDE - 1 || b.top < 1 || b.low > HIGH - 1) out.push(`${id} stands out of the field: ${[b.left, b.right, b.top, b.low].map(Math.round)}`);
  all.forEach(([id, a], i) => all.slice(i + 1).forEach(([other, b]) => { const x = Math.min(a.right, b.right) - Math.max(a.left, b.left), y = Math.min(a.low, b.low) - Math.max(a.top, b.top); if (x > -3 && y > -2) out.push(`${id} lies on ${other} by ${Math.round(x)} x ${Math.round(y)}`); }));
  return out;
}
module.exports = { HIGH, WIDE, boxOf, crowded, edgeOf, linesOf, sizeOf, sizeOfText };
