// Two groups of dots on a square, and a small network that learns where one ends and the
// other begins.
const { Net, gauss, pickSome, seededRandom } = require('./nn');

const clip = (v) => Math.max(-1, Math.min(1, v));
// Each pattern makes one dot of group 0 or 1, in a square from -1 to 1.
const PATTERNS = {
  sides: { name: 'Two sides', about: 'One group on each side. A straight line can split them.',
    make: (k, r) => [(k ? 0.45 : -0.45) + 0.17 * gauss(r), (k ? 0.35 : -0.35) + 0.2 * gauss(r)] },
  corners: { name: 'Opposite corners (XOR)', about: 'Each group holds two opposite corners. No straight line can split them. This is the famous XOR problem.',
    make: (k, r) => { const s = r() < 0.5 ? 1 : -1; return [s * 0.5 + 0.17 * gauss(r), (k ? -s : s) * 0.5 + 0.17 * gauss(r)]; } },
  ring: { name: 'Ring', about: 'One group sits inside a ring made of the other.',
    make: (k, r) => { const a = 2 * Math.PI * r(), d = k ? 0.25 * Math.sqrt(r()) : 0.72 + 0.07 * gauss(r); return [d * Math.cos(a), d * Math.sin(a)]; } },
  spiral: { name: 'Two spirals', about: 'Two arms wound around each other. The hardest of the four.',
    make: (k, r) => { const t = 0.12 + 0.88 * r(), a = 7 * t + (k ? Math.PI : 0); return [0.88 * t * Math.cos(a) + 0.025 * gauss(r), 0.88 * t * Math.sin(a) + 0.025 * gauss(r)]; } },
};

const dots = (pattern, n, random) => Array.from({ length: n }, (_, i) => {
  const label = i % 2, [a, b] = PATTERNS[pattern].make(label, random);
  return { x: [clip(a), clip(b)], y: [label], label };
});

class Boundary {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0; this.random = random;
    this.train = dots(settings.pattern, 120, random);
    this.unseen = dots(settings.pattern, 200, random);
    const middle = settings.units === 0 ? [] : Array(settings.layers).fill(settings.units);
    this.net = new Net([2, ...middle, 1], { output: 'yes' }, random);
  }

  predict(x) { return this.net.forward(x)[0]; } // the chance that a dot here is in group 1
  step() { this.net.learn(pickSome(this.train, this.settings.batch || 24, this.random), this.settings.rate, this.slow); this.steps++; }

  right(examples) { return examples.filter((e) => (this.predict(e.x) > 0.5) === (e.label === 1)).length / examples.length; }
  scores() {
    let loss = 0;
    for (const e of this.unseen) loss += this.net.loss([this.predict(e.x)], e.y);
    return { training: this.right(this.train), unseen: this.right(this.unseen), loss: loss / this.unseen.length };
  }
}

module.exports = { Boundary, PATTERNS };
