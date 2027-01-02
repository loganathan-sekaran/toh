// Word meanings as places on a map. Every word gets two numbers. They are learned from one
// question only: which words turn up near this one?
const { gauss, seededRandom } = require('./nn');
const { open } = require('./shares');

const KINDS = {
  animals: { words: ['cat', 'dog', 'horse', 'bird'], colour: 1 },
  vehicles: { words: ['car', 'bus', 'train', 'bike'], colour: 0 },
  food: { words: ['bread', 'apple', 'soup', 'rice'], colour: 3 },
  people: { words: ['girl', 'boy', 'woman', 'man'], colour: 2 },
};
const FRAMES = [ // sentences are made from these. @animals means any word of that kind.
  ['the', '@animals', 'sleeps', 'on', 'straw'], ['the', '@animals', 'eats', 'and', 'purrs'], ['feed', 'the', '@animals', 'some', 'hay'],
  ['the', '@vehicles', 'drives', 'down', 'the', 'road'], ['park', 'the', '@vehicles', 'near', 'the', 'garage'], ['the', '@vehicles', 'needs', 'new', 'wheels'],
  ['cook', 'the', '@food', 'for', 'dinner'], ['a', 'plate', 'of', 'warm', '@food'], ['taste', 'the', 'fresh', '@food'],
  ['the', '@people', 'reads', 'a', 'book'], ['the', '@people', 'laughs', 'and', 'talks'], ['ask', 'the', '@people', 'a', 'question'],
];
const NAMED = Object.entries(KINDS).flatMap(([kind, k]) => k.words.map((word) => ({ word, kind, colour: k.colour })));

class Meanings {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0; this.random = random;
    this.sentences = Array.from({ length: settings.sentences }, () => FRAMES[Math.floor(random() * FRAMES.length)].map((w) => (w[0] === '@' ? KINDS[w.slice(1)].words[Math.floor(4 * random())] : w)));
    this.vocab = [...new Set([...NAMED.map((n) => n.word), ...FRAMES.flat().filter((w) => w[0] !== '@')])];
    this.id = Object.fromEntries(this.vocab.map((w, i) => [w, i]));
    this.V = this.vocab.length; this.D = settings.size;
    this.place = Float64Array.from({ length: this.V * this.D }, () => 0.15 * gauss(random)); // where each word is
    this.pull = Float64Array.from({ length: this.V * this.D }, () => 0.15 * gauss(random)); // what each word pulls its neighbours towards
    this.lean = new Float64Array(this.V); // how common each word is, so that this need not be part of its place
    this.m = [this.place, this.pull, this.lean].map((w) => new Float64Array(w.length));
    this.sentence = this.sentences[0]; this.centre = 0;
  }

  chances(i) {
    const s = Array.from(this.lean), { D, V } = this;
    for (let j = 0; j < V; j++) for (let d = 0; d < D; d++) s[j] += this.place[i * D + d] * this.pull[j * D + d];
    const top = Math.max(...s); let sum = 0; const p = s.map((v) => { const e = Math.exp(v - top); sum += e; return e; }); return p.map((v) => v / sum);
  }

  // One step: 12 words, each with the words within `reach` of it.
  step() {
    const { D, V } = this, g = [this.place, this.pull, this.lean].map((w) => new Float64Array(w.length)), book = open(this.slow, this.place); let n = 0;
    for (let b = 0; b < (this.settings.batch || 12); b++) {
      const sentence = this.sentences[Math.floor(this.random() * this.sentences.length)], c = Math.floor(this.random() * sentence.length), i = this.id[sentence[c]], p = this.chances(i);
      this.sentence = sentence; this.centre = c;
      for (let k = Math.max(0, c - this.settings.reach); k <= Math.min(sentence.length - 1, c + this.settings.reach); k++) {
        if (k === c) continue;
        n++; const o = this.id[sentence[k]];
        for (let j = 0; j < V; j++) { const e = p[j] - (j === o ? 1 : 0); g[2][j] += e; for (let d = 0; d < D; d++) { g[0][i * D + d] += e * this.pull[j * D + d]; g[1][j * D + d] += e * this.place[i * D + d]; } }
      }
      book.add(g[0]);
    }
    this.steps++;
    [this.place, this.pull, this.lean].forEach((w, q) => { for (let i = 0; i < w.length; i++) { const s = g[q][i] / n; this.m[q][i] = 0.95 * this.m[q][i] + 0.05 * s * s; w[i] -= this.settings.rate * s / (Math.sqrt(this.m[q][i]) + 1e-4); } });
    this.told = book.close(this.place, { rate: this.settings.rate, by: n });
  }

  at(word) { const i = this.id[word]; return Array.from(this.place.slice(i * this.D, (i + 1) * this.D)); }
  // How alike two words are: 1 when they point the same way, -1 when opposite.
  alike(a, b) { const x = this.at(a), y = this.at(b); const dot = x.reduce((s, v, i) => s + v * y[i], 0); return dot / (Math.hypot(...x) * Math.hypot(...y) + 1e-9); }
  nearest(word, n = 3) { return NAMED.filter((o) => o.word !== word).map((o) => ({ ...o, alike: this.alike(word, o.word) })).sort((a, b) => b.alike - a.alike).slice(0, n); }

  scores() {
    const friends = NAMED.reduce((s, w) => s + this.nearest(w.word).filter((o) => o.kind === w.kind).length, 0) / (3 * NAMED.length);
    let inside = 0, a = 0, outside = 0, b = 0;
    NAMED.forEach((x, i) => NAMED.slice(i + 1).forEach((y) => { const v = this.alike(x.word, y.word); if (x.kind === y.kind) { inside += v; a++; } else { outside += v; b++; } }));
    return { friends, gap: Math.max(0, inside / a - outside / b) / 2 };
  }
}

module.exports = { Meanings, KINDS, NAMED };
