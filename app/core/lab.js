// The Lab: a learner's own use case, from their examples to a working model. A project is
// plain data that can be stored:
//   pictures   { labels: ['cat', ...], examples: [{ x: 64 signs 0 1 2, label }] }
//   sentences  { labels: ['happy', 'sad'], examples: [{ text, label }] }
//   maze       { map: 8 rows of 8 signs }
// and `settings` for each. Everything here works without a screen, so it can be tested.
const { MODELS: PICTURE_MODELS, shift } = require('./digits');
const { Mood, clean } = require('./mood');
const { Maze, N } = require('./maze');
const { highest, pickSome, seededRandom } = require('./nn');

const KINDS = {
  pictures: { name: 'Pictures', about: 'Draw small pictures of two to four things, and teach a network to tell them apart.', settings: { model: 'conv', rate: 0.1, moved: false, hold: 4 } },
  sentences: { name: 'Sentences', about: 'Type sentences of two kinds, such as polite and rude, and teach a model to sort new ones.', settings: { model: 'words', rate: 1, hold: 4 } },
  maze: { name: 'Maze', about: 'Build a maze with walls and pits, and let a learner find its way by trial and error.', settings: { curiosity: 0.1, rate: 0.5, patience: 0.9, slip: 0 } },
};
const EMPTY = ['S.......', '........', '........', '........', '........', '........', '........', '.......G'];
const create = (kind, id) => ({ id, kind, name: '', step: 0, labels: kind === 'maze' ? [] : ['', ''], examples: [], map: kind === 'maze' ? EMPTY : null, settings: { ...KINDS[kind].settings } });

// Drawings are kept as 64 signs: 0 paper, 1 soft edge, 2 ink.
const SHADES = [0, 0.45, 1];
const pack = (x) => Array.from(x, (v) => (v > 0.7 ? 2 : v > 0.2 ? 1 : 0)).join('');
const unpack = (text) => Float32Array.from(text, (s) => SHADES[s]);

// Every `hold`th example of each label is kept back for the test, always the same ones.
function split(project) {
  const seen = {}, train = [], test = [];
  for (const e of project.examples) { seen[e.label] = (seen[e.label] || 0) + 1; (seen[e.label] % project.settings.hold === 0 ? test : train).push(e); }
  return { train, test };
}
const counts = (project) => project.labels.map((_, k) => project.examples.filter((e) => e.label === k).length);

// What still stands in the way of training, in plain words. Empty when ready.
function missing(project) {
  if (project.kind === 'maze') {
    const flat = project.map.join('');
    if (!flat.includes('S') || !flat.includes('G')) return 'The maze needs a start and a goal.';
    return new Maze({ own: project.map }).shortest === null ? 'There is no way from the start to the goal. Take away a wall or a pit.' : null;
  }
  const names = project.labels.map((l) => l.trim().toLowerCase());
  if (names.some((l) => !l)) return 'Give every group a name.';
  if (new Set(names).size < names.length) return 'Two groups have the same name.';
  const c = counts(project), least = Math.min(...c), who = project.labels[c.indexOf(least)];
  return least < project.settings.hold ? `Add at least ${project.settings.hold} examples of "${who}". It has ${least}.` : null;
}

// Things worth knowing about the examples, before training.
function advice(project) {
  if (project.kind === 'maze') return [];
  const c = counts(project), out = [], least = Math.min(...c), most = Math.max(...c);
  if (least === 0) return out;
  if (least < 8) out.push('With fewer than about 8 examples of each, the result depends a lot on luck.');
  if (most > 2 * least) out.push(`You have many more of "${project.labels[c.indexOf(most)]}" than of "${project.labels[c.indexOf(least)]}". A model can cheat by always saying the bigger group. Try to keep them even.`);
  const keys = project.examples.map((e) => (project.kind === 'pictures' ? e.x : clean(e.text).join(' ')));
  if (new Set(keys).size < keys.length) out.push('Some examples are exactly the same. If one of them lands in the test, the test is too easy.');
  return out;
}

// The model at work on a project, with the same face as a lesson's model.
class LabRun {
  constructor(project, seed = 1) {
    this.project = project; this.steps = 0; this.kind = project.kind;
    const { settings, labels } = project;
    if (this.kind === 'maze') { this.inner = new Maze({ ...settings, own: project.map }, seed); this.goalSteps = 100; return; }
    const { train, test } = split(project); this.random = seededRandom(seed);
    if (this.kind === 'pictures') {
      const ready = (e) => ({ x: unpack(e.x), label: e.label });
      this.train = train.map(ready); this.test = test.map(ready); this.k = labels.length;
      this.inner = PICTURE_MODELS[settings.model].create(this.random); this.goalSteps = settings.model === 'nearest' ? 20 : 200;
    } else {
      // The mood model answers "how much like the first group".
      this.train = train.map((e) => ({ text: e.text, label: e.label === 0 ? 1 : 0 })); this.test = test.map((e) => ({ text: e.text, label: e.label === 0 ? 1 : 0 }));
      this.inner = new Mood({ model: settings.model, rate: settings.rate, own: [...this.train, ...this.test] }, seed); this.inner.train = this.train; this.inner.unseen = this.test; this.goalSteps = 200;
    }
  }

  step() {
    this.steps++;
    if (this.kind !== 'pictures') { this.inner.step(); return; }
    const { moved, rate } = this.project.settings, nudge = () => Math.floor(this.random() * 3) - 1;
    this.inner.learn(pickSome(this.train, 8, this.random).map((e) => (moved ? { x: shift(e.x, nudge(), nudge()), label: e.label } : e)), rate);
  }

  // The chance of each group for something new: a drawing (64 numbers) or a sentence.
  chances(input) {
    if (this.kind === 'sentences') { const { p } = this.inner.read(input); return [p, 1 - p]; }
    const p = Array.from(this.inner.forward(input).p).slice(0, this.k), sum = p.reduce((a, b) => a + b, 0) || 1; return p.map((v) => v / sum);
  }
  right(list) { return list.length ? list.filter((e) => (this.kind === 'sentences' ? (this.chances(e.text)[0] > 0.5) === (e.label === 1) : highest(this.chances(e.x)) === e.label)).length / list.length : 0; }
  // Test examples it gets wrong, with what it says about them.
  mistakes() { return this.test.map((e) => { const p = this.chances(this.kind === 'sentences' ? e.text : e.x), truth = this.kind === 'sentences' ? 1 - e.label : e.label; return { ...e, truth, says: this.kind === 'sentences' ? (p[0] > 0.5 ? 0 : 1) : highest(p) }; }).filter((e) => e.says !== e.truth); }
  scores() { return this.kind === 'maze' ? this.inner.scores() : { training: this.right(this.train), test: this.right(this.test) }; }
}

// What the result means, and where to go to improve it: { name, text, good, go } where `go`
// is the step that helps most ('examples', 'model' or 'settings'), or null.
function diagnose(project, run) {
  const s = run.scores(), { settings } = project;
  if (run.kind === 'maze') {
    if (s.extra === 0) return { name: 'It found the best way', good: true, go: null, text: `Its route has ${run.inner.shortest} moves, and no shorter safe one exists.` };
    if (s.extra < 1) return { name: 'It found a way', good: true, go: 'settings', text: settings.slip > 0 ? 'It takes a detour. On a slippery floor that may be the wise choice.' : 'A shorter one exists. More curiosity or more attempts may find it.' };
    return { name: 'No way found yet', good: false, go: 'settings', text: run.steps < 100 ? 'Let it try for longer.' : 'The goal may be too far for its patience. Raise patience, or build a shorter maze.' };
  }
  const n = run.test.length, few = n < 6 ? ` With only ${n} test ${n === 1 ? 'example' : 'examples'}, one more or less changes the score a lot.` : '', chance = 1 / project.labels.length;
  if (s.training < Math.max(0.8, chance + 0.2)) return { name: 'Not learned yet', good: false, go: run.steps < run.goalSteps ? null : 'model', text: run.steps < run.goalSteps ? 'It still gets its own examples wrong. Train for longer.' : `It cannot even get its own examples right. ${run.kind === 'sentences' && settings.model === 'words' ? 'Single words may not be enough. Let it look at pairs.' : 'Try another model, or a different learning rate.'}` };
  const slips = run.mistakes().length;
  if (slips >= 2 && s.training - s.test > 0.15) {
    const text = run.kind === 'pictures' && !settings.moved && settings.model !== 'nearest' ? 'Turn on moved copies, or draw more examples, each a little different.' : 'More examples, each a little different, are the best cure.';
    return { name: 'It learned your examples by heart', good: false, go: run.kind === 'pictures' && !settings.moved && settings.model !== 'nearest' ? 'settings' : 'examples', text: `It knows its own examples and stumbles over the ones you kept back. ${text}${few}` };
  }
  if (slips > 0) return { name: 'Nearly there', good: true, go: 'examples', text: `It gets ${n - slips} of the ${n} examples you kept back right. Look at the ${slips === 1 ? 'mistake' : 'mistakes'} below: what do ${slips === 1 ? 'it' : 'they'} have that your other examples lack?${few}` };
  return { name: 'It works', good: true, go: null, text: `It does about as well on the examples you kept back as on its own.${few} Now try it on something new below, and look for things that fool it.` };
}

// A ready-made set of examples, for trying the Lab without drawing or typing first.
function starter(kind, seed = 1) {
  const random = seededRandom(seed), some = (list) => list[Math.floor(random() * list.length)];
  if (kind === 'maze') return { name: 'Castle garden', map: ['S..#....', '.#.#.##.', '.#...#..', '.###.#.#', '...#.#..', '##.#.##.', '...#....', '.P...P.G'] };
  if (kind === 'sentences') {
    const polite = ['please open the window', 'thank you for the lovely meal', 'could you help me please', 'excuse me may I pass', 'thank you very much', 'would you like some tea', 'I am sorry I am late', 'please take a seat', 'could I have the salt please', 'thank you for your help', 'sorry to bother you', 'would you mind waiting please'];
    const rude = ['open the window now', 'give me that', 'hurry up you fool', 'get out of my way', 'shut up now', 'go away', 'what a stupid question', 'move it now', 'give me the salt', 'you are so stupid', 'leave me alone now', 'wait there and shut up'];
    return { name: 'Polite or rude', labels: ['polite', 'rude'], examples: polite.flatMap((text, i) => [{ text, label: 0 }, { text: rude[i], label: 1 }]) };
  }
  const draw = (points) => { const x = new Float32Array(64); for (const [i, j] of points) if (i >= 0 && i < 8 && j >= 0 && j < 8) { x[i * 8 + j] = 1; for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) if (a >= 0 && a < 8 && b >= 0 && b < 8) x[a * 8 + b] = Math.max(x[a * 8 + b], 0.45); } return pack(x); };
  const made = new Set(), fresh = (make) => { let x, k = 0; do x = make(); while (made.has(x) && k++ < 80); made.add(x); return x; }; // no drawing twice
  const circle = () => { const r = some([1.6, 2, 2.4, 2.8, 3.1]), ci = 3.5 + some([-1, -0.5, 0, 0.5, 1]), cj = 3.5 + some([-1, -0.5, 0, 0.5, 1]); return draw(Array.from({ length: 24 }, (_, k) => [Math.round(ci + r * Math.sin(k * Math.PI / 12)), Math.round(cj + r * Math.cos(k * Math.PI / 12))])); };
  const cross = () => { const a = some([0, 1, 2]), di = some([-1, 0, 1]), dj = some([-1, 0, 1]); return draw(Array.from({ length: 8 - 2 * a }, (_, k) => [[a + k + di, a + k + dj], [a + k + di, 7 - a - k + dj]]).flat()); };
  return { name: 'Circle or cross', labels: ['circle', 'cross'], examples: Array.from({ length: 12 }, () => [{ x: fresh(circle), label: 0 }, { x: fresh(cross), label: 1 }]).flat() };
}

module.exports = { KINDS, LabRun, advice, counts, create, diagnose, missing, pack, split, starter, unpack, N };
