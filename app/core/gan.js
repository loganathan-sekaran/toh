// Two networks against each other (a GAN). The forger turns random numbers into dots. The
// detective looks at a dot and says how likely it is to be real.
const { Net, gauss, seededRandom } = require('./nn');

const SHAPES = {
  blob: { name: 'One cloud', about: 'All real dots lie around one place. It looks easy, yet the fakes often swing around it.', make: (r) => [0.35 + 0.13 * gauss(r), 0.3 + 0.13 * gauss(r)] },
  bar: { name: 'A slanted bar', about: 'Real dots lie along a line.', make: (r) => { const t = 1.3 * r() - 0.65; return [t + 0.04 * gauss(r), 0.7 * t + 0.04 * gauss(r)]; } },
  ring: { name: 'A ring', about: 'Real dots lie on a circle. The forger must learn to leave the middle empty.', make: (r) => { const a = 2 * Math.PI * r(); return [0.6 * Math.cos(a) + 0.04 * gauss(r), 0.6 * Math.sin(a) + 0.04 * gauss(r)]; } },
  four: { name: 'Four clouds', about: 'The forger is often tempted to copy only one or two of them.', make: (r) => { const k = Math.floor(4 * r()); return [(k & 1 ? 0.5 : -0.5) + 0.07 * gauss(r), (k & 2 ? 0.5 : -0.5) + 0.07 * gauss(r)]; } },
  moons: { name: 'Two moons', about: 'Two bent bands that reach into each other. A straight line cannot copy them.', make: (r) => { const up = r() < 0.5, a = Math.PI * r(), side = up ? 1 : -1; return [side * (0.5 * Math.cos(a) - 0.22) + 0.04 * gauss(r), side * (0.5 * Math.sin(a) - 0.12) + 0.04 * gauss(r)]; } },
  heart: { name: 'A heart', about: 'A closed line with a dent at the top and a tip at the bottom.', make: (r) => { const a = 2 * Math.PI * r(); return [0.65 * Math.sin(a) ** 3 + 0.03 * gauss(r), 0.04 * (13 * Math.cos(a) - 5 * Math.cos(2 * a) - 2 * Math.cos(3 * a) - Math.cos(4 * a)) + 0.1 + 0.03 * gauss(r)]; } },
  spiral: { name: 'A spiral', about: 'A line that winds outwards. This is the hardest of them.', make: (r) => { const t = 0.15 + 0.85 * Math.sqrt(r()), a = 3.2 * Math.PI * t; return [0.75 * t * Math.cos(a) + 0.03 * gauss(r), 0.75 * t * Math.sin(a) + 0.03 * gauss(r)]; } },
};
const BATCH = 32;

class Gan {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0; this.random = random;
    this.forger = new Net([2, 24, 24, 2], { hidden: 'tanh', glide: 0.5 }, random);
    this.detective = new Net([2, 24, 24, 1], { hidden: 'tanh', output: 'yes', glide: 0.5 }, random);
    this.real = Array.from({ length: 150 }, () => SHAPES[settings.shape].make(random));
    this.seeds = Array.from({ length: 150 }, () => this.noise()); // the same seeds each time, so you can follow each fake
  }
  noise() { return [2 * this.random() - 1, 2 * this.random() - 1]; }
  fakes() { return this.seeds.map((z) => [...this.forger.forward(z)]); }
  judge(x) { return this.detective.forward(x)[0]; }

  step() {
    const { rate, balance, batch = BATCH } = this.settings;
    const make = SHAPES[this.settings.shape].make;
    // The detective studies real dots (answer 1, softened to 0.9) and fakes (answer 0).
    for (let k = 0; k < balance; k++) {
      this.detective.learn([...Array.from({ length: batch }, () => ({ x: make(this.random), y: [0.9] })), ...Array.from({ length: batch }, () => ({ x: this.forger.forward(this.noise()), y: [0] }))], rate, this.slow);
    }
    // The forger is told, through the detective, which way to move each fake to look more real.
    const g = this.forger.zeros(), unused = this.detective.zeros();
    for (let k = 0; k < batch; k++) {
      const outs = this.forger.trace(this.noise()), seen = this.detective.trace(outs[outs.length - 1]);
      const blame = this.detective.back(seen, Float64Array.of((seen[seen.length - 1][0] - 1) / batch), unused);
      this.forger.back(outs, blame, g);
    }
    this.forger.apply(g, rate);
    this.steps++;
  }

  // How far the fakes are from the real dots as a crowd: 0 means the same crowd. It is the
  // energy distance, which notices both fakes in empty places and real places left empty.
  scores() {
    const fakes = this.fakes(), d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const mean = (A, B) => { let s = 0; for (const a of A) for (const b of B) s += d(a, b); return s / (A.length * B.length); };
    const caught = (this.real.filter((x) => this.judge(x) > 0.5).length + fakes.filter((x) => this.judge(x) <= 0.5).length) / (2 * fakes.length);
    const covered = this.real.filter((x) => fakes.some((f) => d(f, x) < 0.12)).length / this.real.length;
    return { apart: Math.sqrt(Math.max(0, 2 * mean(this.real, fakes) - mean(this.real, this.real) - mean(fakes, fakes))), covered, caught };
  }
}

module.exports = { Gan, SHAPES };
