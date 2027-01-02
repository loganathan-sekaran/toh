// Telling three kinds of iris apart by measuring their flowers. The data is Fisher's iris
// set (1936), 50 flowers of each kind. UCI Machine Learning Repository, CC BY 4.0.
const DATA = require('./iris-data.json');
const { Net, highest, oneOf, pickSome, seededRandom, shuffle } = require('./nn');

const KINDS = ['Setosa', 'Versicolor', 'Virginica'];
const MEASURES = ['sepal length', 'sepal width', 'petal length', 'petal width'];
const INPUTS = {
  petals: { name: 'Petal length and width', about: 'The two measurements of the inner leaves.', use: [2, 3] },
  sepals: { name: 'Sepal length and width', about: 'The two measurements of the outer leaves.', use: [0, 1] },
  all: { name: 'All four measurements', about: 'Everything that was measured. The picture still shows the petals.', use: [0, 1, 2, 3] },
};
const LOW = [4.3, 2.0, 1.0, 0.1], HIGH = [7.9, 4.4, 6.9, 2.5]; // the smallest and largest in centimetres
const scaled = (cm, i) => 2 * (cm - LOW[i]) / (HIGH[i] - LOW[i]) - 1; // to between -1 and 1

const MODELS = {
  line: { name: 'No hidden units', about: 'Each kind gets one weighted sum of the measurements, and the highest wins. It can only draw straight borders.' },
  dense: { name: 'Dense network, 8 hidden units', about: 'Can bend its borders. Useful only if the kinds cannot be split by straight ones.' },
  nearest: { name: 'Nearest flower', about: 'Keeps every training flower and copies the answer of the most similar one.' },
};

class Flowers {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0; this.random = random;
    this.use = INPUTS[settings.inputs].use;
    const all = shuffle(DATA, random).map((row) => ({ cm: row.slice(0, 4), x: this.use.map((i) => scaled(row[i], i)), y: oneOf(3, row[4]), label: row[4] }));
    this.train = all.slice(0, 100); this.unseen = all.slice(100);
    this.net = new Net([this.use.length, ...(settings.model === 'dense' ? [8] : []), 3], { output: 'one of' }, random);
  }

  // The chance of each kind.
  predict(x) {
    if (this.settings.model !== 'nearest') return this.net.forward(x);
    if (!this.steps) return [1 / 3, 1 / 3, 1 / 3];
    const far = (e) => e.x.reduce((s, v, i) => s + (v - x[i]) ** 2, 0);
    return this.train.reduce((a, e) => (far(e) < far(a) ? e : a)).y;
  }
  fromCm(cm) { return this.predict(this.use.map((i) => scaled(cm[i], i))); }

  step() { if (this.settings.model !== 'nearest') this.net.learn(pickSome(this.train, this.settings.batch || 16, this.random), this.settings.rate, this.slow); else this.finished = true; this.steps++; }

  right(examples) { return examples.filter((e) => highest(this.predict(e.x)) === e.label).length / examples.length; }
  confusion() {
    const table = KINDS.map(() => KINDS.map(() => 0));
    for (const e of this.unseen) table[e.label][highest(this.predict(e.x))]++;
    return table;
  }
  scores() { return { training: this.right(this.train), unseen: this.right(this.unseen) }; }
}

module.exports = { Flowers, KINDS, MEASURES, INPUTS, MODELS, LOW, HIGH };
