// Guessing the next letter of a word, and so inventing new words. A small recurrent network
// reads one letter at a time and carries a memory along.
const { gauss, pickSome, seededRandom, shuffle } = require('./nn');
const { open } = require('./shares');

const WORDS = {
  animals: { name: 'Animals', about: 'Names such as tiger, rabbit and dolphin.', list: 'tiger lion rabbit dolphin elephant giraffe monkey panda koala zebra horse donkey camel otter badger beaver hamster gerbil parrot pigeon eagle falcon raven sparrow robin swallow turtle lizard gecko python cobra viper salmon trout tuna shark whale seal walrus penguin ostrich turkey chicken rooster duck goose swan heron stork spider beetle cricket hornet wasp butterfly dragonfly mosquito squirrel chipmunk weasel ferret leopard panther cheetah jaguar cougar buffalo bison antelope gazelle reindeer moose hedgehog mole mouse rat badger porcupine armadillo kangaroo wombat wallaby platypus crocodile alligator iguana chameleon salamander newt toad frog octopus lobster shrimp oyster mussel starfish jellyfish seahorse stingray piranha barracuda marlin sardine herring mackerel anchovy canary finch magpie cuckoo kingfisher woodpecker pelican flamingo peacock pheasant quail vulture condor buzzard kestrel'.split(' ') },
  places: { name: 'Made-up villages', about: 'English-sounding places such as ashford and millbury.', list: ['ash', 'mill', 'oak', 'wood', 'brook', 'stone', 'red', 'green', 'white', 'black', 'north', 'west', 'long', 'fair', 'king', 'marl', 'hart', 'wel'].flatMap((a, i) => ['ford', 'bury', 'ton', 'ham', 'ley', 'field', 'well', 'wick'].filter((_, j) => (i + 2 * j) % 3 !== 0).map((b) => a + b)) },
};
const LETTERS = '.abcdefghijklmnopqrstuvwxyz'; // the dot marks the start and the end of a word
const N = 27;

const MODELS = {
  rnn: { name: 'Recurrent network', about: 'Reads letter by letter and keeps a memory of the whole word so far.' },
  pairs: { name: 'Last letter only', about: 'Counts which letter follows which. It has no memory beyond one letter.' },
  triples: { name: 'Last two letters', about: 'Counts what follows each pair of letters. Better, but most pairs are rare, so it soon has nothing to go by.' },
};

const soft = (s) => { const top = Math.max(...s); let sum = 0; const p = s.map((v) => { const e = Math.exp(v - top); sum += e; return e; }); return p.map((v) => v / sum); };

class Letters {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed), H = settings.memory;
    this.settings = settings; this.steps = 0; this.random = random; this.H = H;
    const list = shuffle([...new Set(WORDS[settings.words].list)], random), hold = Math.round(list.length * 0.15);
    this.unseen = list.slice(0, hold); this.train = list.slice(hold);
    const made = (n, scale) => Float64Array.from({ length: n }, () => gauss(random) * scale);
    // letter to memory, memory to memory, memory to answer
    this.w = { x: made(N * H, 0.3), h: made(H * H, 0.6 / Math.sqrt(H)), b: new Float64Array(H), y: made(H * N, 0.3 / Math.sqrt(H)), c: new Float64Array(N) };
    this.m = Object.fromEntries(Object.keys(this.w).map((k) => [k, [new Float64Array(this.w[k].length), new Float64Array(this.w[k].length)]]));
    this.counts = {}; this.example = this.train[0];
  }

  // The chances of each next letter after every letter of `text` (which begins at the dot).
  read(text) {
    if (this.settings.model !== 'rnn') {
      const back = this.settings.model === 'pairs' ? 1 : 2;
      return [...text].map((_, t) => { const key = text.slice(Math.max(0, t + 1 - back), t + 1), row = this.counts[key]; const all = row ? row.reduce((a, b) => a + b) : 0; return { p: LETTERS.split('').map((__, i) => ((row ? row[i] : 0) + 0.05) / (all + 0.05 * N)), h: null }; });
    }
    const { H, w } = this; let h = new Float64Array(H); const out = [];
    for (const ch of text) {
      const i = LETTERS.indexOf(ch), next = new Float64Array(H), before = h;
      for (let a = 0; a < H; a++) { let s = w.b[a] + w.x[i * H + a]; for (let b = 0; b < H; b++) s += before[b] * w.h[b * H + a]; next[a] = Math.tanh(s); }
      h = next;
      const s = Array.from(w.c); for (let a = 0; a < H; a++) for (let k = 0; k < N; k++) s[k] += h[a] * w.y[a * N + k];
      out.push({ p: soft(s), h, before, i });
    }
    return out;
  }

  step() {
    if (this.settings.model !== 'rnn') {
      const back = this.settings.model === 'pairs' ? 1 : 2;
      for (const word of this.train) { const t = `.${word}.`; for (let i = 0; i < t.length - 1; i++) { const key = t.slice(Math.max(0, i + 1 - back), i + 1); (this.counts[key] = this.counts[key] || new Array(N).fill(0))[LETTERS.indexOf(t[i + 1])]++; } }
      this.steps++; this.finished = true; return;
    }
    const { H, w } = this, g = Object.fromEntries(Object.keys(w).map((k) => [k, new Float64Array(w[k].length)])), batch = pickSome(this.train, this.settings.batch || 8, this.random), book = open(this.slow, w.y);
    this.example = batch[0];
    for (const word of batch) {
      const seen = this.read(`.${word}`), want = `${word}.`; let blame = new Float64Array(H);
      // backwards through the word, last letter first
      for (let t = seen.length - 1; t >= 0; t--) {
        const { p, h, before, i } = seen[t], e = p.slice(); e[LETTERS.indexOf(want[t])] -= 1;
        for (let k = 0; k < N; k++) { g.c[k] += e[k]; for (let a = 0; a < H; a++) { g.y[a * N + k] += e[k] * h[a]; blame[a] += e[k] * w.y[a * N + k]; } }
        const back = new Float64Array(H);
        for (let a = 0; a < H; a++) {
          const d = blame[a] * (1 - h[a] * h[a]);
          g.b[a] += d; g.x[i * H + a] += d;
          for (let b = 0; b < H; b++) { g.h[b * H + a] += d * before[b]; back[b] += d * w.h[b * H + a]; }
        }
        blame = back;
      }
      book.add(g.y);
    }
    this.steps++;
    for (const k of Object.keys(w)) for (let i = 0; i < w[k].length; i++) {
      const slope = Math.max(-5, Math.min(5, g[k][i] / batch.length)), [m1, m2] = this.m[k];
      m1[i] = 0.9 * m1[i] + 0.1 * slope; m2[i] = 0.999 * m2[i] + 0.001 * slope * slope;
      w[k][i] -= this.settings.rate * (m1[i] / (1 - 0.9 ** this.steps)) / (Math.sqrt(m2[i] / (1 - 0.999 ** this.steps)) + 1e-8);
    }
    this.told = book.close(w.y, { rate: this.settings.rate, by: batch.length });
  }

  // Make up a word, letter by letter, by drawing from the chances.
  invent(random = Math.random, start = '') {
    let text = `.${start}`;
    while (text.length < 14) {
      const { p } = this.read(text)[text.length - 1]; let r = random(), k = 0;
      while (k < N - 1 && r >= p[k]) r -= p[k++];
      if (k === 0) { if (text.length > 1) break; continue; }
      text += LETTERS[k];
    }
    return text.slice(1);
  }

  // How surprised it is by the real next letter, as the number of equally likely choices.
  choices(list) { let sum = 0, n = 0; for (const word of list) { const seen = this.read(`.${word}`), want = `${word}.`; seen.forEach(({ p }, t) => { sum -= Math.log(Math.max(1e-9, p[LETTERS.indexOf(want[t])])); n++; }); } return Math.exp(sum / n); }
  scores() { return { unseen: this.choices(this.unseen), training: this.choices(this.train.slice(0, 40)) }; }
}

module.exports = { Letters, WORDS, MODELS, LETTERS };
