// Where the nodes of a model at work stand (see AtWork.js): each layer is a column, and at the right is room for the right
// answer and the error. Nothing here draws, so that a test can find what is cut or lies on something else.
const LETTER = 0.6, TOP = 17;
const sizeOfText = (wide) => (wide < 330 ? 11 : 12);
function widthOf(layer, size, r, picture) {
  return Math.max(...layer.nodes.map((n) => (n.pixels ? picture : n.text !== undefined ? n.text.length * size * LETTER + 14 : 2 * r)));
}
// { r, size, side, columns: [{ x, w, name, spots: [{ x, y, w, h }] }] }
function place(view, wide, high) {
  const { layers } = view, size = sizeOfText(wide), most = Math.max(...layers.map((l) => l.nodes.length)), row = (high - TOP - 4) / most, r = Math.min(layers.length > 5 ? 7 : layers.length > 4 ? 9 : 12, row / 2 - 2);
  const picture = Math.min(58, high - TOP - 14, wide * 0.15), tag = Math.min(24, row - 3), side = view.truth || view.error ? Math.max(62, ...[view.truth, view.error].filter(Boolean).map(([name, text]) => Math.max(name.length * 11 * 0.56, text.length * (size + 1) * LETTER + 14))) + 6 : 0;
  const widths = layers.map((l) => widthOf(l, size, r, picture)), room = wide - side - 12, gap = (room - widths.reduce((a, b) => a + b, 0)) / Math.max(1, layers.length - (side ? 0.5 : 1));
  let left = 6;
  const columns = layers.map((l, k) => {
    const w = widths[k], x = left + w / 2; left += w + gap;
    const n = l.nodes.length, step = Math.min(row, l.nodes[0].pixels ? high : 34), from = TOP + (high - TOP - 4) / 2 - (step * (n - 1)) / 2;
    return { x, w, name: l.name, spots: l.nodes.map((node, i) => ({ x, y: from + i * step, w: node.pixels ? picture : node.text !== undefined ? w : 2 * r, h: node.pixels ? picture : node.text !== undefined ? tag : 2 * r })) };
  });
  return { r, size, side, gap, columns };
}
// What is too narrow in it, as a list of texts.
function tight(view, wide, high) {
  const { gap, columns, r } = place(view, wide, high), out = [];
  if (gap < 8) out.push(`only ${Math.round(gap)} points between two layers`);
  if (r < 5) out.push(`units of ${r.toFixed(1)} points`);
  for (const c of columns) for (const s of c.spots) if (s.h < 14) out.push(`a row of ${s.h.toFixed(1)} points`);
  columns.slice(1).forEach((c, k) => { const b = columns[k], apart = c.x - b.x - (c.name.length + b.name.length) * 11 * 0.56 / 2; if (c.name && b.name && apart < 3) out.push(`"${b.name}" touches "${c.name}" by ${Math.round(-apart)}`); });
  return out;
}
module.exports = { TOP, place, tight };
