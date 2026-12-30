// The lessons about measuring models: the example they share adds up, and every name is explained.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { PRACTICE } = require('../practice');
const said = (key) => CONCEPTS[key].map((idea) => idea.say).join(' ');

test('the numbers of the spam filter are right wherever they are named', () => {
  const [tp, fn, fp, tn] = [8, 2, 4, 86], precision = tp / (tp + fp), recall = tp / (tp + fn);
  assert.equal(tp + fn + fp + tn, 100);
  assert.equal(tp + tn, 94); // accuracy: ninety four of a hundred
  assert.equal(fp + tn, 90); // never saying spam: ninety
  assert.equal(Math.round(100 * (2 * precision * recall) / (precision + recall)), 73);
  assert.ok(fp / (fp + tn) > 0.04 && fp / (fp + tn) < 0.05); // a little over four in a hundred
  assert.equal(fn / (tp + fn), 0.2);
  for (const words of ['ninety four of a hundred', 'eight of twelve', 'eight of ten', 'seventy three of a hundred']) assert.ok(said('outcomes').includes(words), words);
});

test('every name of a measure is explained, the letters in the short names with their words', () => {
  const names = { outcomes: ['true positive', 'true negative', 'false positive', 'false negative', 'confusion matrix', 'Accuracy', 'Precision', 'Recall', 'F1 score', 'mean absolute error', 'root mean squared error'],
    thresholds: ['threshold', 'FPR for short', 'FNR for short', 'ROC curve', 'AUC', 'EER for short'], faces: ['Verification', 'Identification', 'FAR for short', 'FRR for short', 'spoof', 'presentation attack', 'bona fide', 'false liveness', 'APCER', 'BPCER'] };
  for (const [key, list] of Object.entries(names)) for (const name of list) assert.ok(said(key).includes(name), `${key}: ${name}`);
  assert.match(CONCEPTS['faces@depth'].map((idea) => idea.say).join(' '), /attack presentation classification error rate.*bona fide presentation classification error rate/);
});

test('each of them says what to check before, during and after training, and in use', () => {
  for (const key of ['outcomes', 'thresholds', 'faces']) {
    const last = CONCEPTS[key][CONCEPTS[key].length - 1].say;
    for (const when of ['Before training', 'During training', /After training|Then test/, /[Ii]n (real )?use/]) assert.match(last, new RegExp(when), key);
  }
});

test('questions with made-up numbers give the share they ask for', () => {
  for (let k = 0; k < 300; k++) {
    const p = PRACTICE.outcomes.find((x) => typeof x === 'function')(Math.random), [alarms, found] = p.ask.match(/\d+/g).map(Number);
    assert.equal(p.options.find((o) => o.right).text, `${found} of ${alarms}`);
    const r = PRACTICE.thresholds.find((x) => typeof x === 'function')(Math.random), [all, missed] = r.ask.match(/\d+/g).map(Number);
    assert.equal(r.options.find((o) => o.right).text, `${(100 * missed) / all}%`);
    for (const { options } of [p, r]) assert.equal(new Set(options.map((o) => o.text)).size, 4);
  }
});

test('reading a graph: a touch finds the nearest value, and a place counts when it lies where it should', () => {
  const { nearestOf, placeRight, readScore } = require('../core/handsOn'), { labsOf } = require('../labs');
  assert.deepEqual([nearestOf([1, 2, 5], 0), nearestOf([1, 2, 5], 3.2), nearestOf([1, 2, 5], 3.6), nearestOf([1, 2, 5], 99)], [0, 1, 2, 2]);
  assert.equal(placeRight({ from: 2, to: 4 }, 4), true); assert.equal(placeRight({ from: 2, to: 4 }, 5), false);
  for (const lab of labsOf('graphs').filter((l) => l.kind === 'read')) {
    assert.deepEqual(readScore(lab, lab.asks.map((a) => a.from)), { right: lab.asks.length, of: lab.asks.length });
    assert.equal(readScore(lab, lab.asks.map(() => -1)).right, 0);
  }
  // what the graphs say is so: the lowest loss, the equal rates, the highest F1, and F1 made of the other two
  const [loss, rates, , f1] = labsOf('graphs'), at = (lab, name) => lab.lines.find((l) => l.name === name).values, valid = at(loss, 'validation');
  assert.equal(loss.xs[valid.indexOf(Math.min(...valid))], 14);
  const k = rates.xs.indexOf(0.5);
  assert.equal(at(rates, 'false positive rate')[k], at(rates, 'false negative rate')[k]);
  at(f1, 'F1').forEach((v, i) => { const p = at(f1, 'precision')[i], r = at(f1, 'recall')[i]; assert.ok(Math.abs(v - (2 * p * r) / (p + r)) < 0.012, `${f1.xs[i]}: ${(2 * p * r) / (p + r)}`); });
  assert.equal(f1.xs[at(f1, 'F1').indexOf(Math.max(...at(f1, 'F1')))], 0.55);
  assert.equal(f1.xs[at(f1, 'precision').findIndex((v) => v >= 0.9)], 0.75);
});
