// Is a sentence happy or sad? Each word gets a weight, and the weights are added up.
const { chance, seededRandom, shuffle, pickSome } = require('./nn');
const { open } = require('./shares');

const GOOD = ['good', 'great', 'lovely', 'fun', 'tasty', 'happy', 'brilliant', 'kind', 'exciting', 'perfect'];
const BAD = ['bad', 'awful', 'boring', 'horrible', 'sad', 'terrible', 'dull', 'rude', 'broken', 'nasty'];
const THINGS = ['film', 'food', 'game', 'book', 'trip', 'song', 'party', 'hotel', 'lesson', 'weather'];

// Every sentence with its true mood. "not good" is sad and "not bad" is happy.
function sentences(tricky, random) {
  const out = [];
  for (const [list, mood] of [[GOOD, 1], [BAD, 0]]) for (const word of list) for (const thing of THINGS) {
    out.push({ text: `the ${thing} was ${word}`, label: mood, tricky: false });
    out.push({ text: `what a ${word} ${thing}`, label: mood, tricky: false });
    out.push({ text: `the ${thing} was not ${word}`, label: 1 - mood, tricky: true });
  }
  const mixed = shuffle(out, random), plain = mixed.filter((s) => !s.tricky), hard = mixed.filter((s) => s.tricky);
  if (tricky === 'all') return { tricky: hard, rest: plain };
  const n = { none: 0, some: 0.2, many: 0.5 }[tricky];
  // 60 tricky ones are always kept back, to test on whatever it was trained on
  return { tricky: hard.slice(0, 60), rest: shuffle([...plain.slice(0, Math.round(280 * (1 - n))), ...hard.slice(60, 60 + Math.round(280 * n))], random) };
}

const MODELS = {
  words: { name: 'Single words', about: 'One weight for each word. The order of the words is lost, as if they were shaken in a bag.' },
  pairs: { name: 'Words and pairs', about: 'Also one weight for each two words in a row, so "not good" can weigh something else than "good".' },
};
const clean = (text) => text.toLowerCase().replace(/[^a-z' ]/g, ' ').split(/\s+/).filter(Boolean);

class Mood {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0; this.random = random;
    if (settings.own) { // sentences typed by a learner: a quarter are kept back
      const all = shuffle(settings.own, random), cut = Math.max(1, Math.round(all.length * 0.75));
      this.train = all.slice(0, cut); this.unseen = all.slice(cut); this.hard = [];
    } else {
      const { tricky, rest } = sentences(settings.tricky, random);
      this.train = rest.slice(0, 200); this.unseen = rest.slice(200); this.hard = tricky;
    }
    this.weight = {}; this.base = 0; this.shown = 0;
  }

  // The parts of a sentence that carry a weight, each with the words it covers.
  parts(text) {
    const w = clean(text), out = w.map((word, i) => ({ key: word, at: [i] }));
    if (this.settings.model === 'pairs') for (let i = 0; i + 1 < w.length; i++) out.push({ key: `${w[i]} ${w[i + 1]}`, at: [i, i + 1] });
    return out;
  }
  read(text) {
    const parts = this.parts(text).map((p) => ({ ...p, weight: this.weight[p.key] || 0, known: this.weight[p.key] !== undefined }));
    return { words: clean(text), parts, p: chance(this.base + parts.reduce((s, p) => s + p.weight, 0)) };
  }

  step() {
    const batch = pickSome(this.train, this.settings.batch || 8, this.random), g = {}; let base = 0;
    // the words of these sentences, in a fixed order, so that their shares can be written down
    const words = this.slow ? [...new Set(batch.flatMap((s) => this.parts(s.text).map((part) => part.key)))] : [], now = () => words.map((key) => this.weight[key] || 0), book = open(this.slow, now());
    for (const s of batch) { const { parts, p } = this.read(s.text), e = (p - s.label) / batch.length; base += e; for (const part of parts) g[part.key] = (g[part.key] || 0) + e; book.add(words.map((key) => g[key] || 0)); }
    // the small pull towards zero (0.002) keeps words that say nothing near zero
    for (const key of Object.keys(g)) this.weight[key] = (this.weight[key] || 0) * (1 - 0.002) - this.settings.rate * g[key];
    this.base -= this.settings.rate * base;
    this.told = book.close(now(), { rate: this.settings.rate, times: batch.length, by: batch.length });
    this.example = batch[0]; this.steps++;
  }

  right(list) { return list.length ? list.filter((s) => (this.read(s.text).p > 0.5) === (s.label === 1)).length / list.length : 0; }
  scores() { return { unseen: this.right(this.unseen), tricky: this.right(this.hard), training: this.right(this.train) }; }
}

module.exports = { Mood, MODELS, GOOD, BAD, clean, sentences };
