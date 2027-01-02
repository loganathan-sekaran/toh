// An autoencoder: squeezes a picture of a digit into a few numbers and rebuilds it.
const { ALL } = require('./digit-pictures');
const { Net, pickSome, seededRandom } = require('./nn');

class Squeeze {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed), { digits, code } = settings;
    this.settings = settings; this.steps = 0; this.random = random; this.code = code; this.shown = 0;
    const wanted = ALL.filter((e) => e.label < digits);
    this.train = wanted.slice(0, Math.floor(wanted.length * 0.8)); this.unseen = wanted.slice(this.train.length, this.train.length + 100);
    this.net = new Net([64, 32, code, 32, 64], { hidden: 'tanh', output: 'yes' }, random);
    // rebuilding nothing in particular: the average picture, whatever goes in
    this.average = Array.from({ length: 64 }, (_, i) => this.train.reduce((s, e) => s + e.x[i], 0) / this.train.length);
  }

  // What is in the middle (the code), and the picture rebuilt from it.
  rebuild(x) { const outs = this.net.trace(x); return { code: outs[2], picture: outs[4] }; }
  // A picture made from a code nobody squeezed.
  imagine(code) {
    let v = Float64Array.from(code);
    for (const l of this.net.layers.slice(2)) {
      const out = Float64Array.from(l.b);
      for (let i = 0; i < l.from; i++) for (let j = 0; j < l.n; j++) out[j] += v[i] * l.w[i * l.n + j];
      const last = l === this.net.layers[3];
      v = out.map((s) => (last ? 1 / (1 + Math.exp(-s)) : Math.tanh(s)));
    }
    return v;
  }

  step() { this.net.learn(pickSome(this.train, this.settings.batch || 16, this.random).map((e) => ({ x: e.x, y: e.x })), this.settings.rate, this.slow); this.steps++; }

  // The average difference in one pixel, from 0 (the same) to 1.
  miss(x, picture) { let s = 0; for (let i = 0; i < 64; i++) s += Math.abs(x[i] - picture[i]); return s / 64; }
  scores() {
    const over = (list, f) => list.reduce((s, e) => s + this.miss(e.x, f(e.x)), 0) / list.length;
    return { unseen: over(this.unseen, (x) => this.rebuild(x).picture), training: over(this.train.slice(0, 100), (x) => this.rebuild(x).picture), average: over(this.unseen, () => this.average) };
  }
}

module.exports = { Squeeze };
