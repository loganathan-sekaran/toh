// The models at work (core/atwork.js): what is shown of each while it learns is what it really does.
const test = require('node:test');
const assert = require('node:assert');
const { BY_KEY } = require('../lessons');
const { SEE, seeDigits, seePuzzle } = require('../core/atwork');
const { midway, walk, leave, lastOf } = require('../core/walk');
const { place, tight } = require('../core/columns');
const { MODELS, best } = require('../core/digits');
const { ALL } = require('../core/digit-pictures');
const { GAMES } = require('../games');
const { Learner } = require('../core/learner');
const PUZZLE_MODELS = require('../core/models').MODELS;

const start = (key, more = {}) => { const l = BY_KEY[key], sim = l.create({ ...l.defaults, ...more }, 1); if (SEE[key](sim)) { sim.part = null; sim.round = null; } return sim; };
// one whole correction, part by part
const go = (sim, see) => { for (let k = 0; k < 20; k++) if (walk(sim, see)) return k + 1; throw new Error('it never ends'); };
const whole = (view, name) => {
  if (!view.layers) return;
  assert.equal(view.wires.length, view.layers.length - 1, name);
  view.wires.forEach((list, k) => list.forEach((w) => { assert.ok(view.layers[k].nodes[w.i] && view.layers[k + 1].nodes[w.j], `${name}: a line from nowhere`); assert.ok(Number.isFinite(w.w) && Number.isFinite(w.blame), `${name}: ${JSON.stringify(w)}`); }));
  for (const l of view.layers) for (const n of l.nodes) { assert.ok(n.text !== undefined || n.pixels || Number.isFinite(n.v), name); assert.ok(!/NaN|undefined/.test(n.text || ''), `${name}: ${n.text}`); }
};

test('every lesson with a model shows it at work', () => {
  for (const key of Object.keys(BY_KEY)) assert.ok(key === 'line' ? BY_KEY.line.create(BY_KEY.line.defaults, 1).inParts : SEE[key], key);
});

test('each correction is told part by part, in sentences that fit beside Pico, and does what a plain step does', () => {
  for (const [key, see] of Object.entries(SEE)) {
    const sim = start(key), plain = BY_KEY[key].create(BY_KEY[key].defaults, 1);
    for (let k = 0; k < 6 && !sim.finished; k++) {
      const parts = go(sim, see); plain.step();
      assert.equal(parts, see.early || sim.round.say.length ? sim.round.say.length : 0, key);
      assert.equal(sim.part, lastOf(sim)); assert.equal(sim.steps, plain.steps, key);
      assert.equal(sim.round.at.length, sim.round.say.length, key);
      for (const words of sim.round.say) { assert.ok(words.length > 15 && words.length <= 150, `${key}: ${words.length} ${words}`); assert.ok(/[.?!]$/.test(words) && !/NaN|undefined/.test(words), `${key}: ${words}`); }
      whole(sim.round, key); whole(see(sim), key);
    }
    assert.deepEqual(sim.scores(), plain.scores(), `${key}: looking at it changes nothing`);
  }
});

test('the numbers are those of the model', () => {
  const sim = start('boundary'), e = () => sim.train[sim.followed];
  walk(sim, SEE.boundary);
  const p = sim.predict(e().x), w = sim.net.layers[0].w[0];
  assert.equal(sim.round.layers[2].nodes[0].text, p.toFixed(2)); assert.equal(sim.round.error[1], (p - e().label).toFixed(2));
  assert.equal(sim.round.wires[0][0].w, w);
  // the blame of a weight is how the loss changes with it
  const loss = () => sim.net.loss([sim.predict(e().x)], e().y), before = loss(); sim.net.layers[0].w[0] += 1e-5; const slope = (loss() - before) / 1e-5; sim.net.layers[0].w[0] = w;
  assert.ok(Math.abs(slope - sim.round.wires[0][0].blame) < 1e-3, `${slope} ${sim.round.wires[0][0].blame}`);
  const chances = SEE.nextword(start('nextword')); assert.equal(chances.layers[2].nodes[0].text, 'paris');
  const letters = start('letters'), view = SEE.letters(letters), word = letters.train[0], seen = letters.read(`.${word}`)[2]; assert.ok(Math.abs(view.layers[2].nodes[0].fill - seen.p['.abcdefghijklmnopqrstuvwxyz'.indexOf(word[2])]) < 1e-9);
});

test('the same example is followed, and it ends up better than it began', () => {
  for (const key of ['boundary', 'flowers', 'squeeze', 'diffusion', 'nextword', 'mood', 'letters', 'attention', 'meanings']) {
    const sim = start(key), first = SEE[key](sim), said = first.say[0];
    for (let k = 0; k < BY_KEY[key].steps; k++) sim.step();
    const last = SEE[key](sim);
    assert.ok(last.close > first.close, `${key}: ${first.now} to ${last.now}`); assert.equal(last.say[0], said, key);
    assert.match(last.done(first), / (goes from|is still) /);
  }
});

test('settings with nothing to look into show the old picture, and all others work', () => {
  assert.equal(SEE.flowers(start('flowers', { model: 'nearest' })), null); assert.equal(SEE.letters(start('letters', { model: 'pairs' })), null); assert.equal(SEE.attention(start('attention', { model: 'even' })), null);
  for (const key of Object.keys(SEE)) for (const s of BY_KEY[key].settings) for (const value of s.values || Object.keys(s.options)) {
    const sim = start(key, { [s.key]: value }); if (!SEE[key](sim)) continue;
    go(sim, SEE[key]); whole(sim.round, `${key} ${s.key}=${value}`);
    for (const words of sim.round.say) assert.ok(words.length <= 160 && !/NaN|undefined/.test(words), `${key} ${s.key}=${value}: ${words.length} ${words}`);
  }
});

test('nothing is cramped, on a small phone as well', () => {
  for (const [wide, high] of [[288, 130], [328, 130], [358, 163], [460, 180]]) for (const key of Object.keys(SEE)) {
    const sim = start(key); for (let k = 0; k < 4; k++) go(sim, SEE[key]);
    if (sim.round.layers) assert.deepEqual(tight(sim.round, wide, high), [], `${key} at ${wide}`);
  }
  assert.ok(tight({ layers: [{ name: 'much too long a name', nodes: [{ text: 'a very long text in here' }] }, { name: 'another long name', nodes: Array.from({ length: 12 }, () => ({ text: 'and one more long text' })) }], wires: [[]] }, 200, 100).length > 2);
  assert.equal(place({ layers: [{ name: '', nodes: [{ v: 1 }] }], wires: [] }, 300, 130).columns.length, 1);
});

test('a finished model stops, and a correction that was begun can be left', () => {
  const tree = start('tree'); while (!tree.finished) go(tree, SEE.tree);
  assert.equal(walk(tree, SEE.tree), true); assert.match(SEE.tree(tree).say[0], /Nothing is left|most mixed/);
  const chess = start('chess'); walk(chess, SEE.chess); assert.ok(midway(chess)); assert.equal(leave(chess, SEE.chess), true); assert.ok(!midway(chess)); assert.equal(chess.steps, 1);
  const net = start('boundary'); walk(net, SEE.boundary); assert.equal(leave(net, SEE.boundary), false); assert.equal(net.round, null); assert.equal(leave(net, null), false);
  const agent = start('agent'); for (let k = 0; k < 30 && !agent.finished; k++) go(agent, SEE.agent);
  assert.match(agent.round.say[3], /answers|gives up/);
  const maze = start('maze'); for (let k = 0; k < 60; k++) go(maze, SEE.maze);
  assert.match(maze.round.say[0], /reached the goal/);
});

test('handwritten digits: the network and one picture', () => {
  for (const kind of ['conv', 'dense']) {
    const { seededRandom } = require('../core/digits'), model = MODELS[kind].create(seededRandom(1)), e = ALL.find((x) => best(model.forward(x.x).p) !== x.label), first = seeDigits(model, e);
    whole(first, kind); assert.deepEqual(tight(first, 288, 130), []); assert.equal(first.layers[0].nodes[0].pixels.length, 64);
    for (let k = 0; k < 150; k++) model.learn(ALL.slice((k * 16) % 1184, (k * 16) % 1184 + 16), 0.1);
    const last = seeDigits(model, e); assert.ok(last.close > first.close); assert.match(last.done(first), /goes from/); assert.match(last.live, /now gets/);
    for (const words of last.say.slice(0, 5)) assert.ok(words.length <= 150, words);
  }
  assert.equal(seeDigits(MODELS.nearest.create(() => 0.5), ALL[0]), null);
});

test('river crossing and the tower: the network while it tries and studies, the notebook while it practises', () => {
  for (const key of ['river', 'hanoi']) {
    const game = GAMES[key], settings = { game: key, model: 'reader', notes: 16, rate: 0.1 }, learner = new Learner(game.puzzle, { ...settings, seed: 1, createNetwork: (p, random) => PUZZLE_MODELS.reader.create(p, random, settings) }), rounds = game.sizes.flatMap((s) => [learner.round(s), learner.round(s)]), round = rounds.find((r) => r.study && r.study.example && r.before), size = round.size, position = round.events[0].position;
    const at = (kind, step, last) => seePuzzle({ kind, step, last, round, notes: 16, position }, game);
    for (const view of [at('attempt', 0, null), at('attempt', 1, round.events[0]), at('practice', 0, null), at('practice', 9, round.practice[8]), ...[0, 1, 2, 3].map((k) => at('study', k, null))]) { assert.ok(view); whole(view, key); if (size < 5) assert.deepEqual(tight(view, 288, 130).filter((t) => !/touches/.test(t)), [], key); }
    assert.equal(at('attempt', 0, null).part, -1); assert.equal(at('study', 2, null).part, 2); assert.ok(at('study', 2, null).wires[1].some((w) => w.blame > 0));
    assert.equal(seePuzzle({ kind: 'attempt', step: 0, last: null, round: { ...round, before: null }, notes: 16, position }, game), null);
  }
});
