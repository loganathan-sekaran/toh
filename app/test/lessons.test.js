// Every lesson in lessons/: complete, consistent, and its model really learns.
const test = require('node:test');
const assert = require('node:assert');
const { TRAINED } = require('../lessons');
const { LEVELS, LESSONS, passed } = require('../path');
const { Net, seededRandom } = require('../core/nn');
const { Line } = require('../core/line');
const { Boundary, PATTERNS } = require('../core/boundary');
const { Flowers } = require('../core/flowers');
const { Clusters } = require('../core/clusters');
const { Squeeze } = require('../core/squeeze');
const { Maze, MAZES } = require('../core/maze');
const { Gan } = require('../core/gan');
const { Letters } = require('../core/letters');
const { Meanings } = require('../core/meanings');
const { Mood } = require('../core/mood');
const { Attention } = require('../core/attention');
const { Tokens } = require('../core/tokens');
const { NextWord } = require('../core/nextword');
const { Rag } = require('../core/rag');
const { Agent, TASKS } = require('../core/agent');

const run = (sim, steps) => { for (let i = 0; i < steps && !sim.finished; i++) sim.step(); return sim; };

test('the path lists every lesson once, on a level that exists', () => {
  assert.equal(new Set(LESSONS.map((l) => l.key)).size, LESSONS.length);
  for (const l of LESSONS) assert.ok(LEVELS[l.level] && l.name && l.kind && l.about.length > 20, l.key);
  assert.ok(passed({ right: 5, of: 6 }) && !passed({ right: 4, of: 6 }) && !passed(undefined));
});

test('every setting of every lesson can be used, and the words for it never break', () => {
  for (const lesson of TRAINED) {
    assert.equal(lesson.measures.filter((m) => m.main).length, 1, lesson.key);
    const changes = [{}, ...lesson.settings.flatMap((s) => (s.values || Object.keys(s.options)).map((v) => ({ [s.key]: v })))];
    for (const s of lesson.settings) assert.ok((s.values || Object.keys(s.options)).includes(lesson.defaults[s.key]), `${lesson.key}: default ${s.key} is on offer`);
    for (const change of changes) {
      const settings = { ...lesson.defaults, ...change }, sim = lesson.create(settings, 3), where = `${lesson.key} ${JSON.stringify(change)}`;
      for (const steps of [0, 1, 2, 30]) {
        run(sim, steps);
        const scores = sim.scores();
        for (const m of lesson.measures) {
          const v = scores[m.key], share = m.share(v);
          assert.ok(Number.isFinite(v) && share >= 0 && share <= 1, `${where}: ${m.key} = ${v}`);
          assert.ok(!/NaN|undefined|Infinity/.test(m.format(v)), where);
        }
        const words = [lesson.status(sim, settings), lesson.diagnose(scores, settings, sim).name, lesson.diagnose(scores, settings, sim).text];
        for (const text of words) assert.ok(text && !/NaN|undefined|null|Infinity/.test(text), `${where}: ${text}`);
        assert.ok(words[0].length < 146, `${where}: the status fits its three lines: ${words[0].length}`);
      }
    }
  }
});

test('the same seed gives the same run', () => {
  for (const lesson of TRAINED) assert.deepEqual(run(lesson.create(lesson.defaults, 5), 12).scores(), run(lesson.create(lesson.defaults, 5), 12).scores(), lesson.key);
});

test('the dense network: every slope matches a numerical check', () => {
  for (const output of ['number', 'yes', 'one of']) for (const hidden of ['tanh', 'relu']) {
    const random = seededRandom(4), net = new Net([3, 5, 4, 3], { output, hidden }, random);
    const batch = [0, 1, 2].map((k) => ({ x: [random() - 0.5, random(), random() - 0.3], y: [k === 0, k === 1, k === 2].map(Number) }));
    const total = () => batch.reduce((s, e) => s + net.loss(net.forward(e.x), e.y), 0) / batch.length;
    const g = net.slopes(batch);
    net.layers.forEach((l, k) => { for (const part of ['w', 'b']) for (let i = 0; i < l[part].length; i++) {
      const keep = l[part][i], h = 1e-5;
      l[part][i] = keep + h; const up = total(); l[part][i] = keep - h; const down = total(); l[part][i] = keep;
      assert.ok(Math.abs((up - down) / (2 * h) - g[k][part][i]) < 1e-6, `${output} ${hidden} layer ${k} ${part}${i}`);
    } });
  }
});

test('level 1: each model learns what its lesson says it learns', () => {
  const line = run(new Line({ model: 'neuron', rate: 0.1, houses: 100, luck: 'none' }, 2), 600);
  assert.ok(Math.abs(line.w - 1.2) < 0.01 && Math.abs(line.b - 0.8) < 0.02, 'finds the true rule when there is no luck');
  assert.ok(run(new Line({ model: 'neuron', rate: 0.7, houses: 30, luck: 'some' }, 2), 100).scores().unseen > 100, 'blows up when the rate is too big');

  const accuracy = (settings, steps = 600) => run(new Boundary({ rate: 0.03, layers: 1, ...settings }, 1), steps).scores().unseen;
  assert.ok(accuracy({ pattern: 'sides', units: 0 }) > 0.97);
  assert.ok(accuracy({ pattern: 'corners', units: 0 }) < 0.8 && accuracy({ pattern: 'corners', units: 8 }) > 0.95);
  assert.equal(Object.keys(PATTERNS).length, 4);

  const flowers = (settings) => run(new Flowers({ model: 'line', rate: 0.03, ...settings }, 1), 200).scores().unseen;
  assert.ok(flowers({ inputs: 'petals' }) > 0.9 && flowers({ inputs: 'sepals' }) < 0.9);

  let found = 0;
  for (let seed = 1; seed <= 20; seed++) { const sim = run(new Clusters({ k: 4, groups: 4, start: 'spread', spread: 'tight' }, seed), 200); assert.ok(sim.finished); found += sim.matches(); }
  assert.equal(found, 20);
});

test('squeeze and rebuild: beats the average picture, and the second half can be used alone', () => {
  const sim = run(new Squeeze({ digits: 3, code: 4, rate: 0.01 }, 1), 400), { unseen, average } = sim.scores();
  assert.ok(unseen < average * 0.7, `${unseen} against ${average}`);
  const { code, picture } = sim.rebuild(sim.unseen[0].x), again = sim.imagine(code);
  assert.ok(picture.every((v, i) => Math.abs(v - again[i]) < 1e-9));
  assert.ok(sim.unseen.every((e) => !sim.train.includes(e)));
});

test('maze: every maze can be solved, and a slippery floor makes it careful', () => {
  const base = { curiosity: 0.1, rate: 0.5, patience: 0.9, slip: 0 };
  assert.deepEqual(Object.keys(MAZES).map((maze) => new Maze({ ...base, maze }).shortest), [13, 35, 7, 14]);
  for (const maze of Object.keys(MAZES)) {
    assert.ok(MAZES[maze].map.length === 8 && MAZES[maze].map.every((row) => row.length === 8), maze);
    assert.ok(run(new Maze({ ...base, maze }, 2), 300).follow().moves <= new Maze({ ...base, maze }).shortest * 1.3, maze);
  }
  const usual = (slip) => [1, 2, 3, 4, 5].map((seed) => run(new Maze({ ...base, maze: 'pits', slip }, seed), 400).follow().moves || 0).sort((a, b) => a - b)[2];
  assert.ok(usual(0.1) > usual(0));
});

test('forger and detective: the fakes move to where the real dots are, and a huge rate ruins it', () => {
  const start = new Gan({ shape: 'four', rate: 0.003, balance: 3 }, 1), before = start.scores(), after = run(start, 500).scores();
  assert.ok(after.apart < before.apart * 0.6 && after.covered > before.covered + 0.3, JSON.stringify([before, after]));
});

test('next letter: the network beats counting on villages, and memorises animals', () => {
  const score = (change, steps = 300) => run(new Letters({ words: 'places', model: 'rnn', memory: 24, rate: 0.01, ...change }, 1), steps).scores();
  const rnn = score({}).unseen, pairs = score({ model: 'pairs' }).unseen, animals = score({ words: 'animals' });
  assert.ok(rnn < pairs * 0.6, `${rnn} against ${pairs}`);
  assert.ok(animals.unseen > animals.training * 1.8);
  const sim = run(new Letters({ words: 'places', model: 'rnn', memory: 24, rate: 0.01 }, 1), 300);
  for (let i = 0; i < 50; i++) assert.match(sim.invent(sim.random, 'wh'), /^wh[a-z]*$/);
  assert.ok(sim.unseen.every((w) => !sim.train.includes(w)));
});

test('word meanings: kinds of words find each other when there is enough to read', () => {
  const middle = (change) => [1, 2, 3, 4, 5].map((seed) => run(new Meanings({ size: 2, reach: 3, sentences: 400, rate: 0.03, ...change }, seed), 600).scores().friends).sort((a, b) => a - b)[2];
  assert.ok(middle({}) > 0.85 && middle({ sentences: 20 }) < 0.6);
});

test('happy or sad: single words cannot learn "not", pairs can, and only if they are shown it', () => {
  const score = (change) => run(new Mood({ model: 'words', tricky: 'many', rate: 1, ...change }, 1), 300);
  assert.ok(score({}).scores().tricky < 0.65);
  assert.ok(score({ model: 'pairs' }).scores().tricky > 0.85);
  const never = score({ model: 'pairs', tricky: 'none' });
  assert.ok(never.scores().unseen > 0.97 && never.scores().tricky < 0.1);
  assert.ok(never.hard.every((s) => never.train.every((t) => t.text !== s.text)));
  assert.equal(never.read('').p > 0 && never.read('').words.length, 0); // an empty sentence is no accident
});

test('attention: it learns where to look, and one number is not enough', () => {
  const score = (change) => run(new Attention({ task: 'lookup', model: 'learned', length: 5, size: 4, rate: 0.01, ...change }, 1), 300).scores();
  assert.ok(score({}).sure > 0.9 && score({ task: 'reverse' }).sure > 0.9 && score({ size: 1 }).right < 0.7 && score({ model: 'even' }).right < 0.6);
});

test('tokens: joining shortens the text, never loses a letter, and favours the language it learned from', () => {
  const sim = run(new Tokens({ text: 'english', pieces: 100 }), 200), { same, other } = sim.scores();
  assert.ok(sim.finished && same < 2 && other > 3);
  for (const text of ['strawberry', 'the farmer was walking', 'zzz qqq', 'Hello, world!']) assert.equal(sim.cut(text).map((p) => p.join('')).join('').replace(/_/g, ''), text.toLowerCase().replace(/\s/g, ''));
  assert.deepEqual(sim.cut(''), []);
});

test('next word: it learns the capitals only if it can look back, and heat changes the daring', () => {
  const sim = run(new NextWord({ context: 3, units: 24, rate: 0.01 }, 1), 300);
  assert.ok(sim.scores().facts >= 0.85 && run(new NextWord({ context: 1, units: 24, rate: 0.01 }, 1), 300).scores().facts < 0.3);
  const list = ['the'], top = (heat) => Math.max(...sim.next(list, heat));
  assert.ok(top(0) === 1 && top(0.5) > top(1) && top(1) > top(2));
  for (const heat of [0, 0.5, 1, 2]) assert.ok(Math.abs(sim.next(list, heat).reduce((a, b) => a + b) - 1) < 1e-9);
  assert.equal(sim.write(['the'], 0).join(' '), sim.write(['the'], 0).join(' '));
});

test('looking things up: meaning beats words, honesty beats bluffing, and a new note is known at once', () => {
  const score = (change) => run(new Rag({ match: 'meaning', fetch: 2, honest: 'yes', library: 'all', ...change }), 50).scores();
  assert.equal(score({}).right, 1);
  assert.ok(score({ match: 'words' }).right < 0.8 && score({ honest: 'no' }).invented > 0.1);
  const sim = new Rag({ match: 'meaning', fetch: 2, honest: 'yes', library: 'all' });
  assert.equal(sim.ask('What is my cat called Pixel?').answer === null || !/Pixel/.test(sim.ask('What is my cat called?').answer), true);
  sim.add('My cat is named Pixel');
  assert.match(sim.ask('What is my cat named?').answer, /Pixel/);
});

test('agent: with tools and memory it reaches every goal, and each lack fails in its own way', () => {
  const score = (change) => { const sim = run(new Agent({ tools: 'both', memory: 3, limit: 6, ...change }, 1), 500); assert.ok(sim.finished && sim.done.length === TASKS.length); return sim.scores(); };
  assert.equal(score({}).right, 1);
  assert.ok(score({ memory: 1 }).right < 0.5 && score({ memory: 1 }).wrong === 0); // stopped, not wrong
  assert.ok(score({ tools: 'calculator' }).wrong > 0.5);
});
