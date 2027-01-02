// A language model in miniature: from the last few words it gives a chance to every word it
// knows, and writes by drawing the next one again and again.
const { Net, pickSome, seededRandom } = require('./nn');

const CAPITALS = { france: 'paris', italy: 'rome', spain: 'madrid', japan: 'tokyo', egypt: 'cairo', peru: 'lima', kenya: 'nairobi', india: 'delhi' };
const SOUNDS = { cow: 'moos', dog: 'barks', cat: 'purrs', duck: 'quacks', lion: 'roars' };
const LIKES = { cow: ['grass', 'hay'], dog: ['bones', 'walks'], cat: ['fish', 'milk'], duck: ['water', 'bread'], lion: ['meat', 'naps'] };
const SENTENCES = [
  ...Object.entries(CAPITALS).map(([land, city]) => `the capital of ${land} is ${city}`),
  ...Object.entries(CAPITALS).map(([land, city]) => `${city} is a city in ${land}`),
  ...Object.entries(SOUNDS).map(([animal, sound]) => `the ${animal} ${sound} in the morning`),
  ...Object.entries(LIKES).flatMap(([animal, things]) => things.map((thing) => `the ${animal} likes ${thing}`)),
  'old stories tell of atlantis', 'old stories tell of narnia', 'the dragon sleeps in old stories',
];
const QUESTIONS = Object.entries(CAPITALS).map(([land, city]) => ({ start: `the capital of ${land} is`, answer: city }));
const INVENTED = ['the capital of atlantis is', 'the capital of narnia is']; // nobody ever told it these

class NextWord {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0; this.random = random;
    this.vocab = ['.', ...new Set(SENTENCES.flatMap((s) => s.split(' ')))]; // the dot starts and ends a sentence
    this.id = Object.fromEntries(this.vocab.map((w, i) => [w, i]));
    const V = this.vocab.length; this.V = V;
    this.examples = SENTENCES.flatMap((s) => { const w = [...s.split(' '), '.']; return w.map((word, i) => ({ x: this.see(w.slice(0, i)), y: Array.from({ length: V }, (_, k) => (k === this.id[word] ? 1 : 0)), start: w.slice(0, i), word })); });
    this.net = new Net([V * settings.context, settings.units, V], { output: 'one of' }, random);
    this.example = this.examples[4];
  }

  // The last few words, each as a row of zeros with a single one.
  see(list) {
    const { context } = this.settings, x = new Float64Array(this.V * context);
    for (let k = 0; k < context; k++) { const word = list[list.length - 1 - k]; x[k * this.V + this.id[word === undefined ? '.' : word]] = 1; }
    return x;
  }
  known(text) { return text.toLowerCase().split(/\s+/).filter((w) => this.id[w] !== undefined && w !== '.'); }

  // Chances for the next word. Heat below 1 sharpens them, above 1 flattens them.
  next(list, heat = 1) {
    const p = this.net.forward(this.see(list)); if (heat === 1) return p;
    if (heat < 0.05) { const top = p.indexOf(Math.max(...p)); return p.map((_, i) => (i === top ? 1 : 0)); }
    const q = p.map((v) => Math.max(v, 1e-12) ** (1 / heat)), sum = q.reduce((a, b) => a + b); return q.map((v) => v / sum);
  }
  best(list) { const p = this.next(list), k = p.indexOf(Math.max(...p)); return { word: this.vocab[k], share: p[k] }; }
  write(start, heat, random = Math.random, most = 12) {
    const out = start.slice();
    while (out.length < most) { const p = this.next(out, heat); let r = random(), k = 0; while (k < p.length - 1 && r >= p[k]) r -= p[k++]; if (k === 0) { if (out.length) break; continue; } out.push(this.vocab[k]); }
    return out;
  }

  step() { const batch = pickSome(this.examples, this.settings.batch || 16, this.random); this.example = batch[0]; this.net.learn(batch, this.settings.rate, this.slow); this.steps++; }

  scores() {
    const facts = QUESTIONS.filter((e) => this.best(e.start.split(' ')).word === e.answer).length / QUESTIONS.length;
    const loss = this.examples.reduce((s, e) => s - Math.log(Math.max(1e-9, this.net.forward(e.x)[this.id[e.word]])), 0) / this.examples.length;
    const invented = INVENTED.reduce((s, t) => s + this.best(t.split(' ')).share, 0) / INVENTED.length;
    return { choices: Math.exp(loss), facts, invented };
  }
}

module.exports = { NextWord, SENTENCES, QUESTIONS, INVENTED };
