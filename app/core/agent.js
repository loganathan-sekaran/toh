// A small agent: it is given a goal and some tools, and works in a loop. Think: what is
// still missing? Act: use one tool. Look: note the result. Stop when nothing is missing.
// The thinking is a few simple rules here. In a real agent a language model does it.
const { seededRandom } = require('./nn');

const PRICES = { apple: 3, pear: 4, loaf: 5, cheese: 9, juice: 6, cake: 14 };
const buy = (items, extra) => ({ needs: items.map(([, thing]) => thing), sum: (p) => items.reduce((s, [n, thing]) => s + n * p[thing], 0), text: (p) => items.map(([n, thing]) => `${n} x ${p[thing]}`).join(' + '), ...extra });
const TASKS = [
  { goal: 'What do 4 apples cost?', ...buy([[4, 'apple']]) },
  { goal: 'What do 3 apples and 2 pears cost?', ...buy([[3, 'apple'], [2, 'pear']]) },
  { goal: 'What do a loaf and 7 juices cost?', ...buy([[1, 'loaf'], [7, 'juice']]) },
  { goal: 'What do 12 cakes cost?', ...buy([[12, 'cake']]) },
  { goal: 'Breakfast: 2 loaves, 1 cheese, 3 juices. The total?', ...buy([[2, 'loaf'], [1, 'cheese'], [3, 'juice']]) },
  { goal: 'What do 6 pears and 6 cheeses cost?', ...buy([[6, 'pear'], [6, 'cheese']]) },
  { goal: 'A picnic: 5 apples, 5 pears, 2 cakes. The total?', ...buy([[5, 'apple'], [5, 'pear'], [2, 'cake']]) },
  { goal: 'What do 13 loaves cost?', ...buy([[13, 'loaf']]) },
];

class Agent {
  constructor(settings, seed = 1) { this.settings = settings; this.steps = 0; this.random = seededRandom(seed); this.done = []; this.begin(0); }

  begin(k) { this.k = k; this.task = TASKS[k]; this.memory = []; this.trail = []; this.over = null; this.moves = 0; }
  remember(thing, value, sure) { this.memory = [...this.memory.filter((m) => m.thing !== thing), { thing, value, sure }].slice(-this.settings.memory); }
  has(thing) { return this.memory.find((m) => m.thing === thing); }

  // One turn of the loop: think, act, look.
  step() {
    if (this.over) this.begin(this.k + 1);
    this.steps++; this.moves++;
    const { tools, limit } = this.settings, prices = tools === 'both' || tools === 'prices', calculator = tools === 'both' || tools === 'calculator';
    const missing = this.task.needs.find((thing) => !this.has(thing)), result = this.has('total');
    const truth = this.task.sum(PRICES);
    let turn;
    if (result) {
      turn = { think: 'Nothing is missing any more.', act: 'Answer', look: `${result.value} coins` };
      this.over = { answer: result.value, right: result.value === truth, truth };
    } else if (missing) {
      const value = prices ? PRICES[missing] : Math.max(1, PRICES[missing] + [-2, -1, 1, 2][Math.floor(4 * this.random())]);
      turn = { think: `I need the price of one ${missing}.`, act: prices ? `Price list: ${missing}` : 'No price list. Guess', look: `${value} coins${prices ? '' : ' (invented)'}` };
      this.remember(missing, value, prices);
    } else {
      const p = Object.fromEntries(this.memory.map((m) => [m.thing, m.value])), sum = this.task.sum(p), text = this.task.text(p);
      // in its head it manages small sums, and slips on bigger ones
      const value = calculator || sum <= 20 ? sum : sum + [-10, -2, 1, 10][Math.floor(4 * this.random())];
      turn = { think: 'I have all the prices. Now add up.', act: calculator ? `Calculator: ${text}` : `In its head: ${text}`, look: `${value}${calculator ? '' : ' (not checked)'}` };
      // the sum is written on the answer sheet and pushes nothing out of memory
      this.memory = [...this.memory, { thing: 'total', value, sure: calculator }];
    }
    this.trail.push(turn);
    if (!this.over && this.moves >= limit) { this.over = { answer: null, right: false, truth }; }
    if (this.over) { this.done.push({ answer: this.over.answer, right: this.over.right, moves: this.moves, stopped: this.over.answer === null }); if (this.k === TASKS.length - 1) this.finished = true; }
  }

  scores() { const n = this.done.length || 1; return { right: this.done.filter((d) => d.right).length / n, wrong: this.done.filter((d) => !d.right && !d.stopped).length / n, moves: this.done.reduce((s, d) => s + d.moves, 0) / n }; }
}

module.exports = { Agent, TASKS, PRICES };
