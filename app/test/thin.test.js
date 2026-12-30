// The lessons that filled the thin sections: the tree learns as its lesson says, and what the others say in numbers is so.
const test = require('node:test');
const assert = require('node:assert/strict');
const { Tree, bestQuestion } = require('../core/tree');
const lesson = require('../lessons/tree');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const { CLASSES } = require('../classes');
const { ageOf } = require('../classes/stages');
const { wayFor } = require('../path');
const { labsOf } = require('../labs');
const { sizeOf } = require('../core/labs');

const grown = (settings, seed = 1) => { const sim = new Tree({ ...lesson.defaults, ...settings }, seed); while (!sim.finished) sim.step(); return sim; };
const middle = (settings, what = 'unseen') => Array.from({ length: 11 }, (_, k) => grown(settings, k + 1).scores()[what]).sort((a, b) => a - b)[5];

test('a tree takes the question that parts the groups best', () => {
  const dots = [[-0.5, 0], [-0.4, 1], [0.4, 0], [0.5, 1]].map(([x, y]) => ({ x: [x, y], label: x > 0 ? 1 : 0 }));
  const { side, at } = bestQuestion(dots);
  assert.equal(side, 0); assert.ok(at > -0.4 && at < 0.4);
  assert.equal(bestQuestion(dots.slice(0, 2)), null); // one colour: nothing to ask
  assert.equal(bestQuestion([{ x: [0, 0], label: 0 }, { x: [0, 0], label: 1 }]), null); // the same place: no question can part them
});

test('some questions are better than one, too many learn the mistakes, and a vote helps', () => {
  const at = (questions, trees = 1) => middle({ questions, trees });
  const one = at(1), seven = at(7), forty = at(40), forest = at(40, 25);
  assert.ok(one < 0.8 && seven > 0.9 && forty < seven - 0.03 && forest > forty + 0.02, JSON.stringify({ one, seven, forty, forest }));
  assert.equal(middle({ questions: 40 }, 'training'), 1);
  assert.ok(middle({ questions: 40, mistakes: 'none' }) > 0.96);
});

test('the tree can be read: its questions lead to colours, and following them gives its answer', () => {
  const sim = grown({ questions: 3 }), words = sim.words();
  assert.equal(words.length, 7);
  assert.equal(words.filter((w) => w.group !== undefined).length, 4);
  assert.match(words[0].text, /^Is it (left of|below) -?\d\.\d\d\?$/);
  assert.equal(sim.words(2).length, 2);
  sim.step(); // nothing happens any more
  assert.equal(sim.steps, 3);
});

test('its diagnoses fit what is seen', () => {
  const name = (now, sim, s = {}) => lesson.diagnose({ unseen: 0.9, training: 0.9, ...now }, { ...lesson.defaults, ...s }, { steps: 3, ...sim }).name;
  assert.equal(name({}, { steps: 0 }), 'Not started yet');
  assert.equal(name({ training: 1, unseen: 0.88 }), 'Too many questions');
  assert.equal(name({ unseen: 0.7 }), 'Too few questions'); assert.equal(name({ unseen: 0.7 }, { finished: true }), 'Too few questions');
  assert.equal(name({}), 'Healthy');
});

test('no section that is on the way of grown-ups is thin any more, and children get theirs', () => {
  const at = (grade, level) => wayFor({ grade }).lessons.filter((l) => l.level === level).map((l) => l.key);
  assert.deepEqual(at('none', 2), ['digits', 'squeeze', 'finding', 'transfer', 'faces']);
  assert.deepEqual(at('none', 3), ['letters', 'meanings', 'mood', 'attention', 'speech', 'translate']);
  assert.deepEqual(at('none', 4), ['maze', 'hanoi', 'river', 'chess', 'robots'].sort((a, b) => at('none', 4).indexOf(a) - at('none', 4).indexOf(b)));
  assert.equal(at('none', 4).pop(), 'robots');
  assert.deepEqual(at('none', 6), ['tokens', 'nextword', 'howtrained', 'rag', 'invented', 'agent']);
  for (const grade of CLASSES) {
    const keys = wayFor({ grade }).lessons.map((l) => l.key), age = ageOf(grade);
    for (const [key, from] of Object.entries({ finding: 8, speech: 8, robots: 8, translate: 9, invented: 9, howtrained: 10, tree: 10, transfer: 12 })) assert.equal(keys.includes(key), age >= from, `${key} at ${age}`);
  }
});

test('each has four labs, the last one advanced, and full marks can be reached', () => {
  for (const key of ['finding', 'transfer', 'speech', 'translate', 'robots', 'howtrained', 'invented']) {
    const labs = labsOf(key);
    assert.deepEqual(labs.map((lab) => !!lab.hard), [false, false, false, true], key);
    for (const lab of labs) assert.ok(sizeOf(lab) >= 4, lab.title);
    for (const lab of labs.filter((l) => l.kind === 'build')) assert.equal(lab.parts.filter((p) => p.good).length, lab.slots, lab.title);
    for (const lab of labs.filter((l) => l.kind === 'read')) for (const ask of lab.asks) assert.ok(lab.xs.some((x) => x >= ask.from && x <= ask.to), ask.ask);
  }
  // what the speech graph says is so
  const [graph] = labsOf('speech'), loud = graph.lines[0].values;
  assert.equal(graph.xs[loud.indexOf(Math.max(...loud))], 0.2);
});

test('the sums in the deeper ideas are right', () => {
  const answer = (key, idea) => PRACTICE[key].find((x) => x.idea === idea).options.find((o) => o.right).text, said = (key) => CONCEPTS[key].map((i) => i.say).join(' ');
  assert.equal(answer('tree@9', 'How mixed is a group?'), `${Math.round(200 * 0.8 * 0.2)}%`);
  assert.equal(answer('transfer@9', 'How little is left to train'), (500 * 4 + 4).toLocaleString('en-US'));
  assert.equal(answer('transfer@11', 'Small corrections to a large matrix'), (2 * 200 * 5).toLocaleString('en-US'));
  assert.equal(answer('speech@9', 'Three kinds of mistake'), `${(100 * (4 + 1 + 5)) / 50}%`);
  assert.equal(Number(answer('speech@11', 'Two chances are multiplied')), Math.round((0.4 * 0.3) / (0.6 * 0.02)));
  assert.equal(answer('translate@9', 'How many looks there are'), (90 * 90).toLocaleString('en-US'));
  assert.equal(answer('robots@9', 'How far until it stops'), `${8 * 4} metres`);
  assert.equal(answer('robots@11', 'Combining two uncertain senses'), `${(50 / 1 + 60 / 4) / (1 / 1 + 1 / 4)} metres`);
  assert.equal(answer('howtrained@9', 'How long reading takes'), (200 * 60 * 100).toLocaleString('en-US'));
  assert.equal(answer('invented@9', 'Mistakes add up'), (0.9 * 0.9).toFixed(2));
  assert.equal(answer('invented@11', 'Is it as sure as it is right?'), `${90 - (100 * 150) / 200} points`);
  assert.equal(answer('finding@11', 'One loss for two tasks'), String(0.4 + 5 * 0.2));
  // a person reads about 130 million words in a year, day and night, and needs more than 70,000 years for ten trillion
  const year = 250 * 60 * 24 * 365;
  assert.ok(Math.round(year / 1e7) === 13 && 1e13 / year > 70000 && /one hundred and thirty million/.test(said('howtrained@9')));
  assert.ok(Math.abs(0.95 ** 10 - 0.6) < 0.01);
});
