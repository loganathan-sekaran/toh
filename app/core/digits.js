// Lesson: reading handwritten digits (supervised learning).
//
// The pictures are 8x8 pixels, each from 0 (blank) to 1 (full ink). Three models learn
// from the same examples and are marked on pictures they have never seen:
//
//   Conv     a small convolutional network: a few 3x3 filters slide over the picture
//   Dense    one hidden layer, every unit looks at the whole picture at once
//   Nearest  pure memory: keeps the examples and answers with the most similar one
//
// Each has forward(x) -> { p, ...what it saw on the way }, learn(batch, rate) for one
// correction, and save()/at() so an earlier moment of training can be looked at again.

const SIZE = 8, PIXELS = 64, CLASSES = 10;

function seededRandom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (random) => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const filled = (length, make) => Float32Array.from({ length }, make);

// Scores to probabilities that add up to 1.
function softmax(scores) {
  let top = -Infinity, sum = 0;
  for (const s of scores) if (s > top) top = s;
  const p = scores.map((s) => Math.exp(s - top));
  for (const v of p) sum += v;
  for (let c = 0; c < p.length; c++) p[c] /= sum;
  return p;
}
const best = (p) => { let b = 0; for (let c = 1; c < p.length; c++) if (p[c] > p[b]) b = c; return b; };

// Unpacks the examples: two pixels per byte, 16 levels of ink. (The source has 17 levels.
// Its two darkest are stored as one.)
function loadDigits(data, base64ToBytes) {
  const bytes = base64ToBytes(data.pixels), examples = [];
  for (let n = 0; n < data.count; n++) {
    const x = new Float32Array(PIXELS);
    for (let i = 0; i < PIXELS / 2; i++) {
      x[2 * i] = (bytes[n * 32 + i] >> 4) / 15;
      x[2 * i + 1] = (bytes[n * 32 + i] & 15) / 15;
    }
    examples.push({ x, label: Number(data.labels[n]) });
  }
  return examples;
}

// The same picture moved by whole pixels. Used to test on something new.
function shift(x, right, down) {
  const out = new Float32Array(PIXELS);
  for (let i = 0; i < SIZE; i++) for (let j = 0; j < SIZE; j++) {
    const a = i - down, b = j - right;
    if (a >= 0 && a < SIZE && b >= 0 && b < SIZE) out[i * SIZE + j] = x[a * SIZE + b];
  }
  return out;
}

// ---------------------------------------------------------------- convolutional
class Conv {
  constructor(random, filters = 6) {
    this.F = filters;
    this.kernel = filled(filters * 9, () => gauss(random) * 0.4); // filters x 3x3
    this.kernelBias = new Float32Array(filters);
    this.out = filled(filters * 9 * CLASSES, () => gauss(random) * Math.sqrt(1 / (filters * 9)));
    this.outBias = new Float32Array(CLASSES);
  }

  weights() { return [this.kernel, this.kernelBias, this.out, this.outBias]; }
  save() { return this.weights().map((w) => Float32Array.from(w)); }
  // The model as it was when `saved` was taken, for looking back in time.
  at(saved) { const m = new Conv(() => 0.5, this.F); m.weights().forEach((w, k) => w.set(saved[k])); return m; }
  size() { return this.weights().reduce((n, w) => n + w.length, 0); }

  forward(x) {
    const { F } = this;
    // 1. Slide each 3x3 filter over the picture: 6x6 places, keep only positive matches.
    const maps = new Float32Array(F * 36);
    for (let f = 0; f < F; f++) for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
      let s = this.kernelBias[f];
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += this.kernel[f * 9 + a * 3 + b] * x[(i + a) * SIZE + j + b];
      maps[f * 36 + i * 6 + j] = s > 0 ? s : 0;
    }
    // 2. Shrink each map to 3x3 by keeping the strongest of every 2x2 block (pooling).
    const pooled = new Float32Array(F * 9), from = new Int32Array(F * 9);
    for (let f = 0; f < F; f++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      let top = -1, at = 0;
      for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
        const q = f * 36 + (2 * i + a) * 6 + 2 * j + b;
        if (maps[q] > top) { top = maps[q]; at = q; }
      }
      pooled[f * 9 + i * 3 + j] = top;
      from[f * 9 + i * 3 + j] = at;
    }
    // 3. One score per digit from everything that was found.
    const scores = Float32Array.from(this.outBias);
    for (let q = 0; q < F * 9; q++) if (pooled[q]) for (let c = 0; c < CLASSES; c++) scores[c] += pooled[q] * this.out[q * CLASSES + c];
    return { maps, pooled, from, p: softmax(scores) };
  }

  // One correction (backpropagation), averaged over the batch.
  learn(batch, rate) {
    const { F } = this, g = this.weights().map((w) => new Float32Array(w.length));
    for (const { x, label } of batch) {
      const { pooled, from, p } = this.forward(x);
      const error = Float32Array.from(p);
      error[label] -= 1; // how far each answer is from what it should have been
      for (let c = 0; c < CLASSES; c++) g[3][c] += error[c];
      for (let q = 0; q < F * 9; q++) {
        let back = 0;
        for (let c = 0; c < CLASSES; c++) { g[2][q * CLASSES + c] += error[c] * pooled[q]; back += error[c] * this.out[q * CLASSES + c]; }
        if (pooled[q] <= 0) continue;
        // the blame goes only to the place in the map that pooling kept
        const f = Math.floor(q / 9), at = from[q] - f * 36, i = Math.floor(at / 6), j = at % 6;
        g[1][f] += back;
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) g[0][f * 9 + a * 3 + b] += back * x[(i + a) * SIZE + j + b];
      }
    }
    this.weights().forEach((w, k) => { for (let i = 0; i < w.length; i++) w[i] -= rate / batch.length * g[k][i]; });
  }
}

// ---------------------------------------------------------------- dense
class Dense {
  constructor(random, hidden = 24) {
    this.H = hidden;
    this.w1 = filled(PIXELS * hidden, () => gauss(random) * Math.sqrt(2 / PIXELS));
    this.b1 = new Float32Array(hidden);
    this.w2 = filled(hidden * CLASSES, () => gauss(random) * Math.sqrt(1 / hidden));
    this.b2 = new Float32Array(CLASSES);
  }

  weights() { return [this.w1, this.b1, this.w2, this.b2]; }
  save() { return this.weights().map((w) => Float32Array.from(w)); }
  at(saved) { const m = new Dense(() => 0.5, this.H); m.weights().forEach((w, k) => w.set(saved[k])); return m; }
  size() { return this.weights().reduce((n, w) => n + w.length, 0); }

  forward(x) {
    const { H } = this, hidden = Float32Array.from(this.b1);
    for (let i = 0; i < PIXELS; i++) if (x[i]) for (let j = 0; j < H; j++) hidden[j] += x[i] * this.w1[i * H + j];
    for (let j = 0; j < H; j++) if (hidden[j] < 0) hidden[j] = 0;
    const scores = Float32Array.from(this.b2);
    for (let j = 0; j < H; j++) if (hidden[j]) for (let c = 0; c < CLASSES; c++) scores[c] += hidden[j] * this.w2[j * CLASSES + c];
    return { hidden, p: softmax(scores) };
  }

  learn(batch, rate) {
    const { H } = this, g = this.weights().map((w) => new Float32Array(w.length));
    for (const { x, label } of batch) {
      const { hidden, p } = this.forward(x);
      const error = Float32Array.from(p);
      error[label] -= 1;
      for (let c = 0; c < CLASSES; c++) g[3][c] += error[c];
      for (let j = 0; j < H; j++) {
        if (!hidden[j]) continue;
        let back = 0;
        for (let c = 0; c < CLASSES; c++) { g[2][j * CLASSES + c] += error[c] * hidden[j]; back += error[c] * this.w2[j * CLASSES + c]; }
        g[1][j] += back;
        for (let i = 0; i < PIXELS; i++) if (x[i]) g[0][i * H + j] += back * x[i];
      }
    }
    this.weights().forEach((w, k) => { for (let i = 0; i < w.length; i++) w[i] -= rate / batch.length * g[k][i]; });
  }
}

// ---------------------------------------------------------------- nearest example
class Nearest {
  constructor(limit = 2000) { this.kept = []; this.limit = limit; }

  save() { return this.kept.length; }
  at(count) { const m = new Nearest(this.limit); m.kept = this.kept.slice(0, count); return m; }
  size() { return this.kept.length * PIXELS; }

  forward(x) {
    const closest = Array(CLASSES).fill(Infinity);
    let match = null, least = Infinity;
    for (const example of this.kept) {
      let d = 0;
      for (let i = 0; i < PIXELS; i++) { const v = x[i] - example.x[i]; d += v * v; }
      if (d < closest[example.label]) closest[example.label] = d;
      if (d < least) { least = d; match = example; }
    }
    // Before it has kept anything, every digit is equally likely.
    return { match, p: softmax(Float32Array.from(closest, (d) => (match ? -2 * d : 0))) };
  }

  // Learning is keeping. It stops when its memory is full.
  learn(batch) {
    for (const example of batch) if (this.kept.length < this.limit && !this.kept.includes(example)) this.kept.push(example);
  }
}

const MODELS = {
  conv: {
    name: 'Convolutional network',
    about: 'Six small 3x3 filters slide over the picture looking for strokes and edges. The same filter is used everywhere, so what it learns in one corner works in every corner.',
    create: (random) => new Conv(random),
  },
  dense: {
    name: 'Dense network',
    about: 'Twenty-four units that each look at the whole picture at once. Every unit has to learn each pixel position separately.',
    create: (random) => new Dense(random),
  },
  nearest: {
    name: 'Nearest example',
    about: 'Pure memory. It keeps every picture it is shown, up to 2,000, and answers with the label of the most similar one.',
    create: () => new Nearest(),
  },
};

// Share of examples the model gets right.
function accuracy(model, examples) {
  let right = 0;
  for (const { x, label } of examples) if (best(model.forward(x).p) === label) right++;
  return right / examples.length;
}

// A fuller report on a set of labelled examples:
//   accuracy   share answered correctly
//   loss       the average error: how little belief it gave the right answer (0 is perfect)
//   confusion  confusion[truth][answer] = how many times a `truth` was read as `answer`
function evaluate(model, examples) {
  const confusion = Array.from({ length: CLASSES }, () => new Array(CLASSES).fill(0));
  let right = 0, loss = 0;
  for (const { x, label } of examples) {
    const { p } = model.forward(x), answer = best(p);
    confusion[label][answer]++;
    if (answer === label) right++;
    loss -= Math.log(Math.max(p[label], 1e-9));
  }
  return { accuracy: right / examples.length, loss: loss / examples.length, confusion };
}

// What the scores say, in the order a practitioner would check them. `scores` are shares
// from 0 to 1: on the training pictures, on unseen pictures, and on unseen pictures moved.
function diagnose({ training, unseen, moved }) {
  if (training < 0.7) {
    return { name: 'Not learned yet', text: 'It still gets many of its own training pictures wrong. Train for longer. If the scores have stopped moving, the learning rate may be too small, or too big.' };
  }
  if (training - unseen > 0.1) {
    return { name: 'Overfitting', text: 'It does much better on the pictures it trained on than on new ones, so it has learned some of them by heart. Give it more pictures to learn from.' };
  }
  if (unseen - moved > 0.2) {
    return { name: 'Easily thrown', text: 'It reads new pictures well, but not when they are moved by one pixel. Turn on moved copies in Design, so that it sees pictures in different positions while it trains.' };
  }
  return { name: 'Healthy', text: 'It scores about the same on its training pictures and on new ones, and copes when a picture is moved. This is what a working model looks like.' };
}

module.exports = { MODELS, Conv, Dense, Nearest, loadDigits, shift, accuracy, evaluate, diagnose, best, softmax, seededRandom, SIZE, PIXELS, CLASSES };
