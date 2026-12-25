const test = require('node:test');
const assert = require('node:assert');
const { hanoi, fewestMoves } = require('../core/hanoi');
const { Learner, Network, seededRandom } = require('../core/learner');
const { MODELS, Table, Dense } = require('../core/models');
const { river, fewestCrossings, safe } = require('../core/river');
const { GAMES } = require('../games');

test('the rules: only top discs move, never onto a smaller one', () => {
  assert.deepEqual(hanoi.play([0, 0], 1), [0, 2]); // smallest disc goes A to C
  assert.equal(hanoi.play([0, 2], 1), null); // big disc cannot land on it
  assert.equal(hanoi.play([0, 0], 3), null); // peg B is empty
});

test('fewestMoves matches a brute-force search', () => {
  for (const size of [1, 2, 3, 4]) {
    const goal = Array(size).fill(2), found = new Map([[goal.join(''), 0]]), queue = [goal];
    while (queue.length) { // moves are reversible, so search outwards from the goal
      const p = queue.shift();
      hanoi.moves.forEach((_, m) => {
        const n = hanoi.play(p, m);
        if (n && !found.has(n.join(''))) { found.set(n.join(''), found.get(p.join('')) + 1); queue.push(n); }
      });
    }
    assert.equal(found.size, 3 ** size);
    for (const [key, moves] of found) assert.equal(fewestMoves([...key].map(Number)), moves);
  }
});

test('the hand-written gradient matches a numerical one', () => {
  const net = new Network(3, 6, seededRandom(3), 5);
  const batch = [{ position: [0, 2, 1], wanted: [0.7, 0.1, 0.2, 0, 0, 0] }, { position: [1], wanted: [0, 0, 0, 1, 0, 0] }];
  for (const name of ['change', 'answer']) {
    const size = name === 'change' ? 3 * 5 * 5 : 5 * 6;
    for (let i = 0; i < size; i++) {
      const lossAt = (shift) => {
        const copy = new Network(3, 6, seededRandom(3), 5);
        copy[name][i] += shift;
        copy.sharpen();
        return copy.learn(batch, 0);
      };
      const slope = (lossAt(1e-5) - lossAt(-1e-5)) / 2e-5;
      const probe = new Network(3, 6, seededRandom(3), 5);
      probe.learn(batch, 0);
      const mine = probe.adam[name === 'change' ? 0 : 1].m[i] / 0.1; // first Adam step stores 0.1 * gradient
      assert.ok(Math.abs(mine - slope) < 1e-6, `${name}[${i}]: ${mine} vs ${slope}`);
    }
  }
});

test('lessons only teach moves that are truly best', () => {
  for (let seed = 1; seed <= 5; seed++) {
    const learner = new Learner(hanoi, { seed });
    for (const size of [1, 2, 3, 3, 4, 4]) {
      learner.practice(size);
      for (const { position, wanted } of learner.books[size].lessons()) {
        const next = hanoi.play(position, wanted.indexOf(Math.max(...wanted)));
        assert.ok(next && fewestMoves(next) === fewestMoves(position) - 1, `seed ${seed}, position ${position}`);
      }
    }
  }
});

test('the study report and the pictures of the network are consistent', () => {
  const learner = new Learner(hanoi, { seed: 4 });
  let seen = 0;
  for (let round = 0; round < 12; round++) {
    const result = learner.round(2);
    if (!result.study) continue;
    const { study } = result;
    assert.ok(study.rightBefore <= study.known && study.rightAfter <= study.known && study.known <= study.met);
    if (!study.example) continue;
    seen++;
    const { example } = study;
    assert.notEqual(example.move, example.wanted);
    assert.equal(example.glow.notes.length, example.position.length);
    for (const column of example.glow.notes) assert.ok(Math.abs(column.reduce((a, b) => a + b) - 1) < 1e-5); // a blend adds up to 1
    assert.ok(Math.abs(example.blame.moves.reduce((a, b) => a + b)) < 1e-5); // errors at the moves cancel out
    assert.ok(Math.max(...example.blame.notes.flatMap((n) => [...n])) <= 1 + 1e-6);
  }
  assert.ok(seen > 0);
});

test('lookup table recalls what it studied and nothing else', () => {
  const table = new Table(6);
  table.learn([{ position: [0, 1], wanted: [0, 0, 0, 1, 0, 0] }]);
  assert.equal(table.ranked([0, 1])[0], 3);
  assert.deepEqual(table.ranked([0, 2]), [0, 1, 2, 3, 4, 5]); // never studied: fixed guess
});

test('dense network: gradient matches a numerical one, and it can fit a lesson', () => {
  // Between them these positions switch on every input, so every weight has a slope to check
  // unless its hidden unit happens to be switched off.
  const batch = [{ position: [0, 2, 1], wanted: [0.7, 0.1, 0.2, 0, 0, 0] }, { position: [1], wanted: [0, 0, 0, 1, 0, 0] },
    { position: [1, 0, 2], wanted: [0, 0, 0, 0, 1, 0] }, { position: [2, 1, 0], wanted: [0, 0.5, 0, 0, 0, 0.5] }];
  const make = () => new Dense(3, 6, seededRandom(2), 5, 3);
  const probe = make();
  probe.learn(batch, 0);
  let live = 0, total = 0;
  probe.weights().forEach((w, k) => {
    for (let i = 0; i < w.length; i++) {
      const lossAt = (shift) => { const copy = make(); copy.weights()[k][i] += shift; return copy.learn(batch, 0); };
      const slope = (lossAt(1e-5) - lossAt(-1e-5)) / 2e-5;
      assert.ok(Math.abs(probe.adam[k].m[i] / 0.1 - slope) < 1e-6, `weights ${k}[${i}]`);
      total++;
      if (Math.abs(slope) > 1e-9) live++;
    }
  });
  assert.ok(live > total * 0.6, `only ${live} of ${total} weights had a slope to check`);
  const net = make();
  for (let i = 0; i < 300; i++) net.learn([batch[1]], 0.05);
  assert.equal(net.ranked([1])[0], 3);
});

test('dense network: the smallest disc always uses the last slot', () => {
  const net = new Dense(3, 6, seededRandom(1), 4, 5);
  assert.equal(net.forward([1]).on[0], net.forward([0, 1]).on[1]);
  assert.throws(() => net.forward([0, 0, 0, 0, 0, 0]), RangeError);
});

test('every model in the registry works with the learner', () => {
  for (const [key, model] of Object.entries(MODELS)) {
    const learner = new Learner(hanoi, { seed: 2, createNetwork: (p, random) => model.create(p, random, { notes: 16 }) });
    let size = 1, studied = 0;
    for (let round = 0; round < 150 && size <= 3; round++) {
      const result = learner.round(size);
      if (result.study) {
        studied++;
        if (result.study.example) assert.equal(!!result.study.example.glow, key === 'reader', key);
      }
      if (result.mastered) size++;
    }
    assert.equal(size, 4, `${key} learns 3 discs`);
    assert.ok(studied > 0);
  }
  assert.equal(new Table(6).shakeUp(), false);
});

test('river crossing: the rules, and 7 crossings is the fewest', () => {
  assert.equal(river.play([0, 0, 0, 0], 0), null); // farmer alone leaves the wolf with the goat
  assert.deepEqual(river.play([0, 0, 0, 0], 2), [1, 0, 1, 0]); // taking the goat is safe
  assert.equal(river.play([1, 0, 1, 0], 1), null); // the wolf is on the other bank
  assert.equal(fewestCrossings(river.start()), 7);
  for (let i = 0; i < 50; i++) assert.ok(safe(river.scramble(4, Math.random)));
});

test('every game can describe every move, and every model learns the river crossing', () => {
  for (const game of Object.values(GAMES)) {
    const size = game.sizes[game.sizes.length - 1], random = seededRandom(5);
    for (let i = 0; i < 40; i++) {
      const position = game.hardStart(size, random);
      assert.ok(!game.puzzle.isSolved(position) && position.join('') !== game.puzzle.start(size).join(''), 'a test start is mixed up');
      game.puzzle.moves.forEach((_, move) => {
        const next = game.puzzle.play(position, move);
        const text = next ? game.moved({ position, move, next }) : game.refused({ position, move, next });
        assert.ok(typeof text === 'string' && !text.includes('undefined'), text);
        assert.ok(game.moveName(move).length > 0);
        if (next && !game.puzzle.isSolved(position)) assert.ok(Math.abs(game.fewest(next) - game.fewest(position)) <= 1);
      });
    }
  }
  // every refusal on the river gives the true reason
  for (let code = 0; code < 16; code++) {
    const position = [8, 4, 2, 1].map((bit) => (code & bit ? 1 : 0));
    if (!safe(position)) continue;
    river.moves.forEach((_, move) => {
      if (river.play(position, move)) return;
      const text = GAMES.river.refused({ position, move }), away = move > 0 && position[move] !== position[0];
      assert.equal(text.includes('other bank'), away, text);
      if (!away) assert.ok(text.includes('would leave the'), text);
    });
  }
  for (const [key, model] of Object.entries(MODELS)) {
    const learner = new Learner(river, { seed: 1, createNetwork: (p, random) => model.create(p, random, { notes: 16 }) });
    let result, rounds = 0;
    do { result = learner.round(4); rounds++; } while (!result.mastered && rounds < 200);
    assert.ok(result.mastered, `${key} learns the crossing`);
    assert.equal(result.moves, 7);
  }
});

test('learns 1 to 8 discs in the fewest moves, and the rule carries to 100 discs', () => {
  for (const seed of [1, 2, 3]) {
    const learner = new Learner(hanoi, { seed });
    let size = 1;
    for (let round = 0; round < 200 && size <= 8; round++) {
      const result = learner.round(size);
      if (result.mastered) { assert.equal(result.moves, 2 ** size - 1); size++; }
    }
    assert.equal(size, 9);
    for (let i = 0; i < 200; i++) {
      const p = hanoi.scramble(100, learner.random);
      const next = hanoi.play(p, learner.network.ranked(p)[0]);
      assert.ok(next, 'legal move');
      // 2**100 is too big for exact arithmetic, so compare which disc moved, and where to
      let target = 2, disc = -1, to = 2;
      p.forEach((peg, k) => { if (peg !== target) { disc = k; to = target; target = 3 - peg - target; } });
      const wanted = p.slice(); wanted[disc] = to;
      assert.deepEqual(next, wanted);
    }
  }
});
