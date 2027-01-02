// One neuron: price = weight x size + base. Learned from made-up house sales.
const { gauss, seededRandom } = require('./nn');

// Sizes in hundreds of square metres, prices in hundreds of thousands. The true rule behind
// the made-up sales is price = 1.2 x size + 0.8, plus luck.
const TRUE = { w: 1.2, b: 0.8 };
const LUCK = { none: 0, some: 0.25, lots: 0.7 };

function houses(n, luck, random) {
  return Array.from({ length: n }, () => {
    const x = 0.5 + 2 * random();
    return { x, y: TRUE.w * x + TRUE.b + LUCK[luck] * gauss(random) };
  });
}

const MODELS = {
  neuron: { name: 'One neuron', about: 'Two numbers to learn: a weight for the size, and a base price. Its answers always lie on a straight line.' },
  average: { name: 'Always the average', about: 'Ignores the size and says the average price every time. Any useful model must beat this one.' },
  nearest: { name: 'Nearest house', about: 'Remembers every sale and gives the price of the house closest in size. It learns the luck along with the rule.' },
};

// The parts of one correction, in their order.
const PARTS = ['input', 'weight', 'output', 'error', 'blame', 'average', 'change'];
const two = (v) => (Math.abs(v) < 1e6 ? Math.round(v * 100) / 100 : v);

class Line {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0;
    this.train = houses(settings.houses, settings.luck, random);
    this.unseen = houses(60, settings.luck, random);
    this.w = 0; this.b = 0; this.last = null;
    this.round = null; this.part = null; // the correction that is shown, and how far into it
    this.trail = []; // where the line was before each correction
    this.average = this.train.reduce((s, e) => s + e.y, 0) / this.train.length;
  }

  predict(x) {
    if (this.settings.model === 'average') return this.steps ? this.average : 0;
    if (this.settings.model === 'nearest') {
      if (!this.steps) return 0;
      return this.train.reduce((a, e) => (Math.abs(e.x - x) < Math.abs(a.x - x) ? e : a)).y;
    }
    return this.w * x + this.b;
  }

  // How the error changes as each number goes up: the slope.
  slope() {
    let w = 0, b = 0;
    for (const { x, y } of this.train) { const e = this.predict(x) - y; w += e * x; b += e; }
    return { w: w / this.train.length, b: b / this.train.length };
  }

  // One correction in its six parts, with every number that comes up. One house is followed through it. The blame is
  // averaged over all of them, and that average is what moves the weight and the base. What is followed for the one
  // house is worked out with two places, as it is written, so that everybody can check the sums.
  look() {
    const n = this.train.length, at = (this.steps * 7 + 3) % n, [x, y] = [two(this.train[at].x), two(this.train[at].y)], { w, b } = this, { rate } = this.settings, slope = this.slope();
    const weighed = two(two(w) * x), guess = two(weighed + two(b)), error = two(guess - y), after = { w: w - rate * slope.w, b: b - rate * slope.b };
    // the blame of every house, as it is written: what they add up to, divided by how many they are, is the average
    const houses = this.train.map((e, k) => { const off = k === at ? error : two(this.predict(e.x) - e.y), size = two(e.x); return { k, size, off, blame: two(off * size) }; }), sum = (key) => two(houses.reduce((s, h) => s + h[key], 0));
    return { houses, total: { w: sum('blame'), b: sum('off') }, at, n, x, y, w, b, rate, weighed, guess, error, blame: { w: error * x, b: error }, slope, after, miss: this.miss(this.train), missAfter: this.train.reduce((s, e) => s + Math.abs(after.w * e.x + after.b - e.y), 0) / n };
  }
  // Whether it can be watched part by part: only the neuron, and only as long as its numbers mean something.
  get inParts() { return this.settings.model === 'neuron' && !this.broken; }
  // Goes one part on. The last part is the change itself, and with it the correction is done. True when it is.
  walk() {
    if (!this.inParts) { this.step(); return true; }
    if (this.part === null || this.part === PARTS.length - 1) { this.round = this.look(); this.part = 0; return false; }
    if (this.part === PARTS.length - 2) { this.step(); return true; }
    this.part++;
    return false;
  }

  step() {
    if (this.inParts) {
      const now = this.look();
      this.round = now; this.part = PARTS.length - 1; // it shows the whole correction, done
      this.w = now.after.w; this.b = now.after.b;
      this.last = { before: { w: now.w, b: now.b }, slope: now.slope };
      this.trail.push([now.w, now.b]);
      if (Math.abs(this.w) > 1e6) this.broken = true; // the corrections grew without end
    }
    this.steps++;
    if (this.settings.model !== 'neuron') this.finished = true; // these learn everything at once
  }

  // The average miss, in the units of the price.
  miss(examples) { return examples.reduce((s, e) => s + Math.abs(this.predict(e.x) - e.y), 0) / examples.length; }
  scores() { return { training: this.miss(this.train), unseen: this.miss(this.unseen) }; }
}

module.exports = { Line, MODELS, PARTS, TRUE, LUCK };
