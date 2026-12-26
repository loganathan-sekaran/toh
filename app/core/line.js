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

class Line {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0;
    this.train = houses(settings.houses, settings.luck, random);
    this.unseen = houses(60, settings.luck, random);
    this.w = 0; this.b = 0; this.last = null;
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

  step() {
    if (this.settings.model === 'neuron' && !this.broken) {
      const g = this.slope(), before = { w: this.w, b: this.b };
      this.w -= this.settings.rate * g.w;
      this.b -= this.settings.rate * g.b;
      this.last = { before, slope: g };
      if (Math.abs(this.w) > 1e6) this.broken = true; // the corrections grew without end
    }
    this.steps++;
    if (this.settings.model !== 'neuron') this.finished = true; // these learn everything at once
  }

  // The average miss, in the units of the price.
  miss(examples) { return examples.reduce((s, e) => s + Math.abs(this.predict(e.x) - e.y), 0) / examples.length; }
  scores() { return { training: this.miss(this.train), unseen: this.miss(this.unseen) }; }
}

module.exports = { Line, MODELS, TRUE, LUCK };
