// A decision tree on two groups of dots: it asks one question after the other, each about one number of the dot, and
// takes the question that parts the groups best. With several trees, each learns from a draw of its own, and they vote.
const { PATTERNS } = require('./boundary');
const { seededRandom } = require('./nn');

const clip = (v) => Math.max(-1, Math.min(1, v));
const MISTAKES = {
  none: { name: 'All labels are right', about: 'Every dot has the colour it should have.', share: 0 },
  some: { name: 'One label in ten is wrong', about: 'As in real data. A tree that asks too much learns the mistakes too.', share: 0.1 },
};
function dots(pattern, n, mistakes, random) {
  return Array.from({ length: n }, (_, i) => { const [a, b] = PATTERNS[pattern].make(i % 2, random), wrong = random() < mistakes; return { x: [clip(a), clip(b)], label: wrong ? 1 - (i % 2) : i % 2 }; });
}
const ones = (list) => list.reduce((n, e) => n + e.label, 0);
// How mixed a group is, times its size: 0 when all are alike.
const mixed = (n, k) => (n ? (2 * k * (n - k)) / n : 0);

// The question that leaves the two halves the least mixed: { side: 0 or 1, at, gain }, or null when there is none.
function bestQuestion(list) {
  const n = list.length, k = ones(list), now = mixed(n, k);
  let best = null;
  if (now === 0) return null;
  for (const side of [0, 1]) {
    const sorted = list.slice().sort((a, b) => a.x[side] - b.x[side]);
    let left = 0;
    for (let i = 1; i < n; i++) {
      left += sorted[i - 1].label;
      if (sorted[i].x[side] === sorted[i - 1].x[side]) continue;
      const gain = now - mixed(i, left) - mixed(n - i, k - left);
      if (!best || gain > best.gain) best = { side, at: (sorted[i].x[side] + sorted[i - 1].x[side]) / 2, gain };
    }
  }
  return best;
}
const leaf = (list, deep) => ({ list, deep, p: list.length ? ones(list) / list.length : 0.5, ask: bestQuestion(list) });
const leaves = (node) => (node.yes ? [...leaves(node.yes), ...leaves(node.no)] : [node]);
// One more question, where it helps the most. False when nothing is left to ask.
function grow(root) {
  const open = leaves(root).filter((l) => l.ask);
  if (!open.length) return false;
  const at = open.reduce((a, b) => (b.ask.gain > a.ask.gain ? b : a)), { side, at: where } = at.ask;
  at.yes = leaf(at.list.filter((e) => e.x[side] < where), at.deep + 1);
  at.no = leaf(at.list.filter((e) => e.x[side] >= where), at.deep + 1);
  return true;
}
const endOf = (root, x) => { let node = root; while (node.yes) node = x[node.ask.side] < node.ask.at ? node.yes : node.no; return node; };

class Tree {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed), share = MISTAKES[settings.mistakes].share;
    this.settings = settings; this.steps = 0; this.finished = false;
    this.train = dots(settings.pattern, 120, share, random);
    this.unseen = dots(settings.pattern, 300, 0, random); // the new dots have the right colours, to see what was understood
    this.roots = Array.from({ length: settings.trees }, () => leaf(settings.trees === 1 ? this.train : this.train.map(() => this.train[Math.floor(random() * this.train.length)]), 0));
  }
  step() {
    if (this.finished) return;
    const grown = this.roots.filter(grow).length;
    if (grown) this.steps++;
    this.finished = !grown || this.steps >= this.settings.questions;
  }
  predict(x) { return this.roots.reduce((s, root) => s + endOf(root, x).p, 0) / this.roots.length; }
  right(list) { return list.filter((e) => (this.predict(e.x) > 0.5) === (e.label === 1)).length / list.length; }
  scores() {
    const asked = this.roots.reduce((s, root) => s + this.unseen.reduce((n, e) => n + endOf(root, e.x).deep, 0) / this.unseen.length, 0) / this.roots.length;
    return { training: this.right(this.train), unseen: this.right(this.unseen), asked };
  }
  // The first tree in words: [{ deep, text }], from the top down.
  words(most = 16) {
    const out = [], walk = (node, deep, lead) => {
      if (out.length >= most) return;
      if (!node.yes) { out.push({ deep, text: `${lead}${node.p > 0.5 ? 'orange' : 'blue'}`, group: node.p > 0.5 ? 1 : 0 }); return; }
      out.push({ deep, text: `${lead}Is it ${node.ask.side ? 'below' : 'left of'} ${node.ask.at.toFixed(2)}?` });
      walk(node.yes, deep + 1, 'Yes: '); walk(node.no, deep + 1, 'No: ');
    };
    walk(this.roots[0], 0, '');
    return out;
  }
}

module.exports = { MISTAKES, Tree, bestQuestion };
