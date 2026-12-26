const test = require('node:test');
const assert = require('node:assert');
const { KINDS, LabRun, advice, create, diagnose, missing, pack, split, starter, unpack } = require('../core/lab');

const ready = (kind, change = {}) => { const p = { ...create(kind, 1), ...starter(kind) }; return { ...p, settings: { ...p.settings, ...change } }; };
const train = (p, seed = 1) => { const run = new LabRun(p, seed); for (let i = 0; i < run.goalSteps; i++) run.step(); return run; };

test('a new use case says what is missing, and a ready-made one is complete', () => {
  assert.match(missing(create('pictures', 1)), /name/);
  assert.match(missing({ ...create('sentences', 1), labels: ['a', 'A '] }), /same name/);
  assert.match(missing({ ...create('sentences', 1), labels: ['a', 'b'] }), /at least 4/);
  assert.equal(missing(create('maze', 1)), null);
  assert.match(missing({ ...create('maze', 1), map: ['S#......', '##......', ...Array(5).fill('........'), '.......G'] }), /no way/);
  for (const kind of Object.keys(KINDS)) assert.equal(missing(ready(kind)), null, kind);
});

test('test examples are kept apart from training, a fair share of each group', () => {
  for (const kind of ['pictures', 'sentences']) for (const hold of [2, 3, 4, 5]) {
    const p = ready(kind, { hold }), { train: a, test: b } = split(p);
    assert.equal(a.length + b.length, p.examples.length);
    for (const k of [0, 1]) assert.equal(b.filter((e) => e.label === k).length, Math.floor(12 / hold));
    assert.ok(b.every((e) => !a.includes(e)));
  }
});

test('drawings survive being stored', () => {
  const x = Float32Array.from({ length: 64 }, (_, i) => [0, 0.45, 1][i % 3]);
  assert.deepEqual(Array.from(unpack(pack(x))), Array.from(x));
  assert.deepEqual(JSON.parse(JSON.stringify(ready('pictures'))), ready('pictures'));
});

test('every ready-made use case trains with every model, and its reading makes sense', () => {
  const models = { pictures: ['conv', 'dense', 'nearest'], sentences: ['words', 'pairs'], maze: [undefined] };
  for (const kind of Object.keys(KINDS)) for (const model of models[kind]) {
    const p = ready(kind, model ? { model } : {}), run = train(p), verdict = diagnose(p, run);
    assert.ok(verdict.text && !/undefined|NaN/.test(verdict.name + verdict.text), verdict.text);
    if (kind === 'maze') { assert.equal(run.scores().extra, 0); continue; }
    assert.ok(run.scores().training > 0.9 && run.scores().test >= 0.6, `${kind} ${model} ${JSON.stringify(run.scores())}`);
    const p1 = run.chances(kind === 'pictures' ? unpack(p.examples[0].x) : 'thank you');
    assert.ok(p1.length === 2 && Math.abs(p1[0] + p1[1] - 1) < 1e-6);
    if (kind === 'sentences') assert.ok(p1[0] > 0.5, 'the first group means the first group');
    assert.equal(run.mistakes().length, Math.round((1 - run.scores().test) * run.test.length));
  }
});

test('nonsense examples are not called a success', () => {
  const p = ready('pictures'); // the same drawings with names given at random
  p.examples = p.examples.map((e, i) => ({ ...e, label: (i >> 1) % 2 }));
  const verdict = diagnose(p, train(p));
  assert.ok(verdict.name !== 'It works', verdict.name);
});

test('advice notices uneven and repeated examples', () => {
  const p = ready('sentences');
  assert.equal(advice(p).length, 0);
  assert.equal(advice(ready('pictures')).length, 0);
  assert.ok(advice({ ...p, examples: [...p.examples, p.examples[0]] }).some((t) => /exactly the same/.test(t)));
  assert.ok(advice({ ...p, examples: p.examples.filter((e, i) => e.label === 0 || i < 8) }).some((t) => /many more/.test(t)));
});
