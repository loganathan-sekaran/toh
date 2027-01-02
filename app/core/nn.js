// A small dense network of any shape, used by several lessons. Plain JavaScript.
//
//   const net = new Net([2, 8, 1], { output: 'yes' }, random)
//   net.forward(x)            the answer, as a list of numbers
//   net.learn(batch, rate)    one correction from a list of { x, y }
//
// `output` is what the last layer means:
//   'number'  any number, judged by the squared error
//   'yes'     a chance between 0 and 1 for each output, judged on its own
//   'one of'  chances that add up to 1, for picking one of several classes
// `glide` is how much of the last corrections' direction is kept in the next one.
const { seededRandom } = require('./digits');
const { open } = require('./shares');

function gauss(random) {
  return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}
const SQUASH = {
  tanh: { f: Math.tanh, slope: (out) => 1 - out * out },
  relu: { f: (v) => (v > 0 ? v : 0), slope: (out) => (out > 0 ? 1 : 0) },
  none: { f: (v) => v, slope: () => 1 },
};
const chance = (v) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, v))));

class Net {
  constructor(sizes, { hidden = 'tanh', output = 'number', adam = true, decay = 0, glide = 0.9 } = {}, random = Math.random) {
    this.sizes = sizes; this.hidden = hidden; this.output = output; this.adam = adam; this.decay = decay; this.glide = glide; this.steps = 0;
    this.layers = sizes.slice(1).map((n, k) => {
      const from = sizes[k], scale = Math.sqrt((hidden === 'relu' ? 2 : 1) / from);
      return { from, n, w: Float64Array.from({ length: from * n }, () => gauss(random) * scale), b: new Float64Array(n) };
    });
    this.memory = this.layers.map((l) => ({ w1: new Float64Array(l.w.length), w2: new Float64Array(l.w.length), b1: new Float64Array(l.n), b2: new Float64Array(l.n) }));
  }

  size() { return this.layers.reduce((sum, l) => sum + l.w.length + l.b.length, 0); }

  // What every layer gives out, the input first and the answer last.
  trace(x) {
    const outs = [x];
    this.layers.forEach((l, k) => {
      const input = outs[k], out = new Float64Array(l.n), last = k === this.layers.length - 1;
      for (let j = 0; j < l.n; j++) {
        let s = l.b[j];
        for (let i = 0; i < l.from; i++) s += input[i] * l.w[i * l.n + j];
        out[j] = last ? s : SQUASH[this.hidden].f(s);
      }
      if (last && this.output === 'yes') for (let j = 0; j < l.n; j++) out[j] = chance(out[j]);
      if (last && this.output === 'one of') {
        const top = Math.max(...out); let sum = 0;
        for (let j = 0; j < l.n; j++) sum += out[j] = Math.exp(out[j] - top);
        for (let j = 0; j < l.n; j++) out[j] /= sum;
      }
      outs.push(out);
    });
    return outs;
  }

  forward(x) { const outs = this.trace(x); return outs[outs.length - 1]; }

  // How wrong an answer is. Zero is perfect.
  loss(p, y) {
    let sum = 0;
    for (let j = 0; j < p.length; j++) {
      if (this.output === 'number') sum += (p[j] - y[j]) ** 2 / 2;
      else if (this.output === 'yes') sum -= y[j] * Math.log(Math.max(p[j], 1e-9)) + (1 - y[j]) * Math.log(Math.max(1 - p[j], 1e-9));
      else if (y[j]) sum -= y[j] * Math.log(Math.max(p[j], 1e-9));
    }
    return sum;
  }

  zeros() { return this.layers.map((l) => ({ w: new Float64Array(l.w.length), b: new Float64Array(l.n) })); }

  // Backpropagation for one example. Given the blame on each output, adds each weight's
  // share to `g` and returns the blame on each input.
  back(outs, blame, g) {
    for (let k = this.layers.length - 1; k >= 0; k--) {
      const l = this.layers[k], input = outs[k], before = new Float64Array(l.from);
      for (let j = 0; j < l.n; j++) {
        if (!blame[j]) continue;
        g[k].b[j] += blame[j];
        for (let i = 0; i < l.from; i++) { g[k].w[i * l.n + j] += blame[j] * input[i]; before[i] += blame[j] * l.w[i * l.n + j]; }
      }
      if (k > 0) for (let i = 0; i < l.from; i++) before[i] *= SQUASH[this.hidden].slope(input[i]);
      blame = before;
    }
    return blame;
  }

  // Move every weight against its share of the blame.
  apply(g, rate) {
    this.steps++;
    const nudge = (w, d, m1, m2, decay) => {
      for (let i = 0; i < w.length; i++) {
        const slope = d[i] + decay * w[i];
        if (!this.adam) { w[i] -= rate * slope; continue; }
        // Adam: a running average of the slope, and of its size, so each weight finds its own pace
        m1[i] = this.glide * m1[i] + (1 - this.glide) * slope; m2[i] = 0.999 * m2[i] + 0.001 * slope * slope;
        w[i] -= rate * (m1[i] / (1 - this.glide ** this.steps)) / (Math.sqrt(m2[i] / (1 - 0.999 ** this.steps)) + 1e-8);
      }
    };
    this.layers.forEach((l, k) => { const m = this.memory[k]; nudge(l.w, g[k].w, m.w1, m.w2, this.decay); nudge(l.b, g[k].b, m.b1, m.b2, 0); });
  }

  slopes(batch, book = open(false)) {
    const g = this.zeros();
    for (const { x, y } of batch) {
      const outs = this.trace(x), p = outs[outs.length - 1];
      this.back(outs, Float64Array.from(p, (v, j) => (v - y[j]) / batch.length), g);
      book.add(g[g.length - 1].w);
    }
    return g;
  }

  // `tell`: how the examples come together in one weight of the last layer is kept in `told` (see shares.js).
  learn(batch, rate, tell = false) {
    const { w } = this.layers[this.layers.length - 1], book = open(tell, w);
    this.apply(this.slopes(batch, book), rate);
    this.told = book.close(w, { rate, times: batch.length, by: batch.length });
  }
}

const pickSome = (list, n, random) => Array.from({ length: n }, () => list[Math.floor(random() * list.length)]);
function shuffle(list, random) {
  const out = list.slice();
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}
const highest = (p) => { let at = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[at]) at = i; return at; };
const oneOf = (n, at) => Array.from({ length: n }, (_, i) => (i === at ? 1 : 0));

module.exports = { Net, gauss, chance, pickSome, shuffle, highest, oneOf, seededRandom };
