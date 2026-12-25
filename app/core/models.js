// The models you can choose between. Each one plugs into the same Learner and is taught
// the same way: practice fills the notebook, then the model studies the notebook.
// What differs is what the model is able to keep, and that decides whether it can cope
// with positions and sizes it has not studied.
//
// A model needs ranked(position), learn(batch, rate) and shakeUp(random).
const { Network, best } = require('./learner');

const gauss = (random) => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

// Pure memory: the best move for each exact position it has studied. Nothing else.
class Table {
  constructor(moves) {
    this.A = moves;
    this.memory = new Map();
  }

  ranked(position) {
    const order = Array.from({ length: this.A }, (_, m) => m);
    const known = this.memory.get(position.join(''));
    // A position it has never studied gets the same fixed guess every time.
    return known === undefined ? order : [known, ...order.filter((m) => m !== known)];
  }

  learn(batch) {
    for (const { position, wanted } of batch) this.memory.set(position.join(''), best(wanted));
    return 0;
  }

  // Nothing to loosen: a memory has no habits. Saying so lets the learner report it truthfully.
  shakeUp() { return false; }
}

// A plain dense network, in the spirit of the original DQN in this repository (which has
// two or three hidden layers and a different input): one input for every (disc slot, peg)
// pair, one hidden layer, one score per move. The smallest disc always
// uses the last slot. What it learns about a slot says nothing about the next slot.
class Dense {
  constructor(symbols, moves, random, hidden = 32, slots = 12) {
    Object.assign(this, { S: symbols, A: moves, H: hidden, slots });
    const inputs = slots * symbols;
    this.w1 = Float64Array.from({ length: inputs * hidden }, () => gauss(random) * Math.sqrt(2 / slots));
    this.b1 = new Float64Array(hidden);
    this.w2 = Float64Array.from({ length: hidden * moves }, () => gauss(random) * Math.sqrt(1 / hidden));
    this.b2 = new Float64Array(moves);
    this.resetAdam();
  }

  weights() { return [this.w1, this.b1, this.w2, this.b2]; }

  resetAdam() {
    this.adam = this.weights().map((w) => ({ m: new Float64Array(w.length), v: new Float64Array(w.length) }));
    this.steps = 0;
  }

  forward(position) {
    const { H, A, S } = this, first = this.slots - position.length;
    if (first < 0) throw new RangeError(`This network has ${this.slots} disc slots and cannot take ${position.length} discs`);
    const on = position.map((peg, i) => (first + i) * S + peg); // the inputs that are switched on
    const h = Float64Array.from(this.b1);
    for (const i of on) for (let j = 0; j < H; j++) h[j] += this.w1[i * H + j];
    for (let j = 0; j < H; j++) if (h[j] < 0) h[j] = 0;
    const score = Float64Array.from(this.b2);
    for (let j = 0; j < H; j++) if (h[j]) for (let a = 0; a < A; a++) score[a] += h[j] * this.w2[j * A + a];
    return { on, h, score };
  }

  ranked(position) {
    const { score } = this.forward(position);
    return Array.from(score.keys()).sort((a, b) => score[b] - score[a]);
  }

  // One small improvement towards the wanted move probabilities (backpropagation).
  learn(batch, rate) {
    const { H, A } = this, g = this.weights().map((w) => new Float64Array(w.length));
    let loss = 0;
    for (const { position, wanted } of batch) {
      const { on, h, score } = this.forward(position);
      const top = Math.max(...score), e = score.map((x) => Math.exp(x - top)), sum = e.reduce((x, y) => x + y);
      const back = new Float64Array(H);
      for (let a = 0; a < A; a++) {
        const p = e[a] / sum, d = (p - wanted[a]) / batch.length;
        loss -= wanted[a] * Math.log(p + 1e-12) / batch.length;
        g[3][a] += d;
        for (let j = 0; j < H; j++) if (h[j]) { g[2][j * A + a] += d * h[j]; back[j] += d * this.w2[j * A + a]; }
      }
      for (let j = 0; j < H; j++) if (h[j]) { g[1][j] += back[j]; for (const i of on) g[0][i * H + j] += back[j]; }
    }
    this.steps++;
    const c1 = 1 - 0.9 ** this.steps, c2 = 1 - 0.999 ** this.steps;
    this.weights().forEach((w, k) => {
      const { m, v } = this.adam[k];
      for (let i = 0; i < w.length; i++) {
        m[i] = 0.9 * m[i] + 0.1 * g[k][i];
        v[i] = 0.999 * v[i] + 0.001 * g[k][i] * g[k][i];
        w[i] -= rate * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-7);
      }
    });
    return loss;
  }

  shakeUp(random) {
    for (const w of [this.w1, this.w2]) for (let i = 0; i < w.length; i++) w[i] = 0.3 * w[i] + 0.1 * gauss(random);
    this.resetAdam();
  }
}

// `largest` is the biggest puzzle the model can take in at all.
const MODELS = {
  reader: {
    name: 'Note reader',
    about: 'Reads the position one piece at a time and carries a small note from piece to piece. Too little memory to memorise many positions, so on a growing puzzle it has to find a rule.',
    study: 'backprop', largest: Infinity,
    create: (p, random, { notes }) => new Network(p.symbols, p.moves.length, random, notes),
  },
  dense: {
    name: 'Dense network',
    about: 'A plain dense network in the spirit of the original DQN in this repository: one input for each piece and place, and one hidden layer of 32 units. What it learns for one piece does not carry to the next.',
    study: 'backprop', largest: 12,
    create: (p, random) => new Dense(p.symbols, p.moves.length, random),
  },
  table: {
    name: 'Lookup table',
    about: 'Pure memory. It stores the best move for every exact position it has studied and knows nothing about any other position.',
    study: 'memory', largest: Infinity,
    create: (p) => new Table(p.moves.length),
  },
};

module.exports = { MODELS, Table, Dense };
