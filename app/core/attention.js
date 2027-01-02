// Attention, the heart of a transformer, in its smallest form. To write each answer the
// model scores every item it was given, turns the scores into shares that add up to one,
// and reads the items in those shares.
//   query: what the answer is looking for      key: what an item has to offer
const { gauss, seededRandom } = require('./nn');
const { open } = require('./shares');

const NAMES = ['Ann', 'Ben', 'Cem', 'Dia', 'Eva', 'Fay', 'Gus', 'Hal'];
const TASKS = {
  lookup: { name: 'Look it up', about: 'Each person holds a number. Then one name is asked. Whom to look at depends on the question.' },
  reverse: { name: 'Say it backwards', about: 'Repeat a row of numbers in reverse. Where to look depends only on the place.' },
  copy: { name: 'Say it again', about: 'Repeat the row as it was.' },
};
const DIGITS = 8;

class Attention {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed), D = settings.size;
    this.settings = settings; this.steps = 0; this.random = random; this.D = D; this.L = settings.length;
    const made = (n) => Float64Array.from({ length: n * D }, () => 0.5 * gauss(random));
    // For a look-up, queries and keys belong to names. For the others, to places in the row.
    this.n = settings.task === 'lookup' ? NAMES.length : this.L;
    this.q = made(this.n); this.k = made(this.n);
    this.m = [new Float64Array(this.q.length), new Float64Array(this.k.length)];
    this.tests = Array.from({ length: 100 }, () => this.make()); this.example = this.tests[0];
  }

  make() {
    const { L, random } = this, digits = Array.from({ length: L }, () => Math.floor(DIGITS * random()));
    if (this.settings.task === 'lookup') {
      const who = NAMES.map((_, i) => i); for (let i = who.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [who[i], who[j]] = [who[j], who[i]]; }
      const ask = Math.floor(L * random());
      return { digits, keys: who.slice(0, L), asks: [who[ask]], wants: [digits[ask]] };
    }
    const places = digits.map((_, i) => i);
    return { digits, keys: places, asks: places, wants: this.settings.task === 'copy' ? digits : digits.slice().reverse() };
  }

  // For one question: the share of attention on each item, and the chance of each digit.
  look(e, ask) {
    if (this.settings.model === 'even') { const a = e.keys.map(() => 1 / e.keys.length); return { a, p: this.mix(e, a) }; }
    const { D } = this, s = e.keys.map((key) => { let v = 0; for (let d = 0; d < D; d++) v += this.q[ask * D + d] * this.k[key * D + d]; return v; });
    const top = Math.max(...s); let sum = 0; const a = s.map((v) => { const x = Math.exp(v - top); sum += x; return x; }).map((v) => v / sum);
    return { a, p: this.mix(e, a) };
  }
  mix(e, a) { const p = new Array(DIGITS).fill(0); a.forEach((share, i) => { p[e.digits[i]] += share; }); return p; }

  step() {
    const many = this.settings.batch || 8;
    const gq = new Float64Array(this.q.length), gk = new Float64Array(this.k.length), { D } = this, book = open(this.slow, this.q);
    for (let b = 0; b < many; b++) {
      const e = this.make(); this.example = e;
      if (this.settings.model === 'even') continue;
      e.asks.forEach((ask, t) => {
        const { a, p } = this.look(e, ask), right = Math.max(1e-6, p[e.wants[t]]), n = many * e.asks.length;
        e.keys.forEach((key, i) => { // more on items that hold the right digit, less on the others
          const push = (a[i] - (e.digits[i] === e.wants[t] ? a[i] / right : 0)) / n;
          for (let d = 0; d < D; d++) { gq[ask * D + d] += push * this.k[key * D + d]; gk[key * D + d] += push * this.q[ask * D + d]; }
        });
      });
      book.add(gq);
    }
    this.steps++;
    if (this.settings.model === 'even') { this.finished = true; return; }
    [[this.q, gq], [this.k, gk]].forEach(([w, g], z) => { for (let i = 0; i < w.length; i++) { this.m[z][i] = 0.95 * this.m[z][i] + 0.05 * g[i] * g[i]; w[i] -= this.settings.rate * g[i] / (Math.sqrt(this.m[z][i]) + 1e-4); } });
    this.told = book.close(this.q, { rate: this.settings.rate, times: many, by: many });
  }

  scores() {
    let right = 0, n = 0, sure = 0;
    for (const e of this.tests) e.asks.forEach((ask, t) => { const { p } = this.look(e, ask); if (p.indexOf(Math.max(...p)) === e.wants[t]) right++; sure += p[e.wants[t]]; n++; });
    return { right: right / n, sure: sure / n };
  }
}

module.exports = { Attention, TASKS, NAMES, DIGITS };
