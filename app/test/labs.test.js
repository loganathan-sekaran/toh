const test = require('node:test');
const assert = require('node:assert/strict');
const { LABS, hasLab, labsOf, ACTS } = require('../labs');
const { HANDS_ON, LAB_BADGES, PASS, accuracy, better, isRight, labBadges, labPassed, missed, offered, plan, pointsFor, ready, shuffled, sizeOf, standing, verdict } = require('../core/labs');

test('every lab is well formed: bins that are all used, cards with a reason, texts that fit a phone', () => {
  assert.ok(Object.keys(LABS).length >= 10);
  for (const [key, lab] of Object.entries(LABS)) {
    assert.ok(lab.title.length <= 40 && lab.intro.length <= 140, key);
    assert.ok(lab.tasks.length >= 2, `${key} has fewer than two labs`);
    assert.equal(new Set(lab.tasks.map((task) => task.title)).size, lab.tasks.length, `${key}: two labs with one name`);
    assert.deepEqual(labsOf(key).map((l) => l.id), lab.tasks.map((_, k) => `${key}:${k}`));
    for (const task of lab.tasks) {
      assert.ok(task.title.length <= 34 && task.ask.length <= 150, `${key}: ${task.title}`);
      assert.ok(sizeOf(task) >= 4, `${key}: ${task.title}`);
      if (task.kind === 'order') {
        assert.ok(task.steps.length >= 4 && task.steps.length <= 8 && task.why.length <= 170, task.title);
        assert.equal(new Set(task.steps).size, task.steps.length);
        continue;
      }
      if (task.kind === 'line') {
        assert.equal(task.axes.length, 2); assert.equal(task.groups.length, 2);
        assert.ok(task.train.length >= 10 && task.test.length >= 8 && task.why.length <= 190, task.title);
        for (const group of [0, 1]) assert.ok(task.train.filter((d) => d.group === group).length >= 4 && task.test.filter((d) => d.group === group).length >= 3);
        continue;
      }
      if (task.kind === 'tune') { assert.ok(task.why.length <= 190); continue; }
      if (task.kind === 'pairs') {
        assert.ok(task.pairs.length >= 5 && task.pairs.length <= 7, task.title);
        assert.equal(new Set(task.pairs.map((p) => p.left)).size, task.pairs.length);
        assert.equal(new Set(task.pairs.map((p) => p.right)).size, task.pairs.length);
        for (const pair of task.pairs) assert.ok(pair.left.length <= 16 && pair.right.length <= 40 && pair.why.length >= 15 && pair.why.length <= 120, pair.left);
        continue;
      }
      if (task.kind === 'build') {
        for (const part of task.parts) assert.ok(part.text.length <= 50 && part.why.length >= 15 && part.why.length <= 120, part.text);
        for (const reply of task.replies) assert.ok(reply.length <= 220, reply);
        continue;
      }
      if (task.kind === 'teach') {
        assert.equal(task.groups.length, 2);
        assert.ok(task.items.length >= 6 && task.test.length >= 5 && task.why.length <= 190);
        for (const label of [0, 1]) assert.ok(task.items.filter((item) => item.label === label).length >= 3 && task.test.filter((item) => item.label === label).length >= 2);
        continue;
      }
      if (task.kind === 'read') {
        assert.ok(task.graph && task.x.name && task.y.name && task.asks.length >= 4 && task.lines.length <= 3, task.title);
        for (const { name, values } of task.lines) assert.ok(values.length === task.xs.length && values.every((v) => v >= 0 && v <= task.y.to), `${task.title}: ${name}`);
        // every place can be touched, and is not most of the graph
        for (const ask of task.asks) { const n = task.xs.filter((x) => x >= ask.from && x <= ask.to).length; assert.ok(n >= 1 && n <= task.xs.length / 2 && ask.ask.length <= 90 && ask.why.length <= 120, ask.ask); }
        continue;
      }
      if (task.kind === 'gate') {
        // scores from 0 to 1, enough of them for the limit to mean something, and new cases to try the threshold on
        assert.equal(task.names.length, 2); assert.ok(task.why.length <= 190 && task.limit > 0 && task.limit < 0.2, task.title);
        for (const scores of [task.no, task.yes, task.test.no, task.test.yes]) assert.ok(scores.length >= 12 && scores.every((s) => s >= 0 && s <= 1), task.title);
        continue;
      }
      if (task.kind === 'balance') { assert.equal(task.names.length, 2); assert.ok(task.why.length <= 190); continue; }
      if (task.kind === 'fix') {
        // a table to clean: rows to keep, to correct and to remove, each with its reason
        for (const what of [0, 1, 2]) assert.ok(task.cards.some((card) => card.bin === what), `${key}: ${task.title} has no row of kind ${what}`);
        for (const card of task.cards) {
          assert.equal(card.cells.length, task.columns.length);
          assert.ok(card.why.length >= 15 && card.why.length <= 120, `${key}: ${card.why}`);
          // a row to correct says where, and what the right value is, and that differs from what stands there
          if (card.bin === 1) { assert.ok(card.at >= 0 && card.at < task.columns.length && typeof card.to === 'string' && card.to !== card.cells[card.at], card.why); }
        }
        continue;
      }
      assert.equal(task.kind, 'sort');
      assert.ok(task.ask.length <= 110, task.ask);
      assert.ok(task.bins.length >= 2 && task.bins.length <= 4);
      for (const bin of task.bins) assert.ok(bin.length <= 24, bin);
      // every bin is the right answer of some card, and none takes more than three quarters of them
      for (let b = 0; b < task.bins.length; b++) {
        const n = task.cards.filter((card) => card.bin === b).length;
        assert.ok(n >= 1, `${key}: nothing belongs in "${task.bins[b]}"`);
        assert.ok(n <= Math.ceil((task.cards.length * 3) / 4), `${key}: too much belongs in "${task.bins[b]}"`);
      }
      for (const card of task.cards) {
        assert.ok(card.bin >= 0 && card.bin < task.bins.length);
        assert.ok(card.why.length >= 15 && card.why.length <= 120, `${key}: ${card.why}`);
        assert.ok(card.text.length >= 8 && card.text.length <= 80, `${key}: ${card.text}`);
      }
    }
  }
});

test('the dataset cleanup lesson has tables to clean by hand, and a duplicate comes after its first copy', () => {
  assert.equal(hasLab('cleaning'), true);
  assert.equal(hasLab('digits'), false);
  assert.equal(ACTS.length, 3);
  const tables = LABS.cleaning.tasks.filter((task) => task.kind === 'fix');
  assert.equal(tables.length, 3); // two regular ones and an advanced one
  assert.equal(tables.filter((table) => table.hard).length, 1);
  for (const table of tables) {
    const copies = table.cards.map((card, k) => table.cards.findIndex((c) => c.cells.join('|') === card.cells.join('|')) < k);
    assert.ok(copies.some(Boolean));
    table.cards.forEach((card, k) => { if (copies[k]) assert.equal(card.bin, 2); });
    assert.equal(sizeOf(table), table.cards.filter((card) => card.bin !== 0).length);
  }
});

test('a run of cards asks for every card and every step once, mixed by the seed', () => {
  for (const lab of Object.values(LABS)) for (const task of lab.tasks.filter((t) => !HANDS_ON.includes(t.kind))) {
    const run = plan(task, 3);
    assert.equal(run.length, sizeOf(task));
    assert.deepEqual(run.slice().sort((a, b) => a - b), run.map((_, k) => k));
  }
  const cards = LABS.rules.tasks[1];
  assert.deepEqual(plan(cards, 3), plan(cards, 3));
  assert.notDeepEqual(plan(cards, 3), plan(cards, 4));
  assert.deepEqual(shuffled([1, 2, 3, 4, 5], 9).sort(), [1, 2, 3, 4, 5]);
  assert.deepEqual(labsOf('digits'), []);
  // the labs of the app are of several kinds, and three of them are done by hand, not answered
  const kinds = new Set(Object.values(LABS).flatMap((lab) => lab.tasks.map((task) => task.kind)));
  assert.deepEqual([...kinds].sort(), ['balance', 'build', 'fix', 'gate', 'line', 'order', 'pairs', 'read', 'sort', 'teach', 'tune']);
  assert.deepEqual(HANDS_ON, ['fix', 'line', 'tune', 'pairs', 'build', 'teach', 'balance', 'gate', 'read', 'order']);
  // and every lesson begins with one that is done by hand
  for (const [key, lab] of Object.entries(LABS)) assert.ok(HANDS_ON.includes(lab.tasks[0].kind), key);
  assert.equal(sizeOf(LABS.numbers.tasks[0]), 10);
  assert.equal(sizeOf(LABS.basics.tasks[0]), LABS.basics.tasks[0].test.length);
});

test('the steps of an order task are offered mixed, and a card belongs in one bin', () => {
  const task = LABS.project.tasks[1];
  for (const seed of [1, 2, 3, 4, 5]) {
    const mix = offered(task, seed);
    assert.deepEqual(mix.slice().sort((a, b) => a - b), task.steps.map((_, k) => k));
    assert.ok(mix.some((n, i) => n !== i));
  }
  assert.deepEqual(offered({ steps: ['only'] }, 1), [0]);
  const cards = LABS.rules.tasks[1];
  assert.equal(isRight(cards, 0, cards.cards[0].bin), true);
  assert.equal(isRight(cards, 0, 1 - cards.cards[0].bin), false);
});

test('accuracy is the share of right first answers, a lab is passed with two stars, and the better run stays', () => {
  assert.equal(accuracy({ right: 7, of: 9 }), 77);
  assert.equal(accuracy({ right: 9, of: 9 }), 100);
  assert.equal(accuracy({ right: 0, of: 9 }), 0);
  assert.equal(accuracy(undefined), 0);
  assert.equal(accuracy({ right: 0, of: 0 }), 0);
  assert.equal(PASS, 2);
  assert.equal(labPassed({ right: 7, of: 10 }), true); // more than two thirds: two stars
  assert.equal(labPassed({ right: 6, of: 10 }), false);
  assert.equal(labPassed({ right: 6, of: 9 }), false); // exactly two thirds is not more
  assert.equal(labPassed(undefined), false);
  assert.deepEqual(better(undefined, { right: 3, of: 9 }), { right: 3, of: 9 });
  assert.deepEqual(better({ right: 8, of: 9 }, { right: 3, of: 9 }), { right: 8, of: 9 });
  assert.deepEqual(better({ right: 3, of: 9 }, { right: 8, of: 9 }), { right: 8, of: 9 });
  assert.deepEqual(better({ right: 9, of: 9 }, { right: 12, of: 12 }), { right: 12, of: 12 }); // the same accuracy on a lab that has grown
  assert.match(verdict({ right: 9, of: 9 }), /Well trained/);
  assert.match(verdict({ right: 19, of: 20 }), /Very accurate/);
  assert.match(verdict({ right: 8, of: 10 }), /good fit/);
  assert.match(verdict({ right: 2, of: 10 }), /underfitting/);
});

test('an advanced lab pays double', () => {
  assert.equal(pointsFor({ right: 5, of: 9 }), 20);
  assert.equal(pointsFor({ right: 5, of: 9 }, true), 40);
  const hard = Object.entries(LABS).flatMap(([key, lab]) => labsOf(key).filter((l) => l.hard));
  assert.ok(hard.length >= 5, 'there are enough advanced labs for the highest badge');
  assert.ok(labsOf('cleaning').some((l) => l.hard && l.columns), 'the cleanup lesson has an advanced table');
  // every lesson with an advanced lab has regular ones before it
  for (const [key] of Object.entries(LABS)) { const labs = labsOf(key); assert.ok(!labs[0].hard, key); assert.ok(labs.filter((l) => !l.hard).length >= 2, key); }
});

test('the next lesson asks for two stars in one lab of this one', () => {
  const two = { right: 7, of: 10 }, one = { right: 5, of: 10 };
  assert.equal(ready({}, ['a:0', 'a:1']), false);
  assert.equal(ready({ 'a:0': one }, ['a:0', 'a:1']), false);
  assert.equal(ready({ 'a:0': one, 'a:1': two }, ['a:0', 'a:1']), true);
  assert.equal(ready({ 'b:0': two }, ['a:0', 'a:1']), false); // a lab of another lesson does not count
  assert.equal(ready({}, []), true); // a lesson without labs asks for nothing
  assert.equal(ready(undefined, undefined), true);
});

test('the labs have badges of their own, and the advanced labs the higher ones', () => {
  const labs = ['a', 'b', 'c', 'd', 'e', 'f'], full = { right: 10, of: 10 }, ok = { right: 8, of: 10 }, low = { right: 3, of: 10 };
  assert.equal(LAB_BADGES.length, 6);
  assert.deepEqual(labBadges({}, labs), []);
  assert.deepEqual(labBadges(undefined, undefined), []);
  assert.deepEqual(labBadges({ a: low }, labs), []);
  assert.deepEqual(labBadges({ a: ok }, labs), ['lab1']);
  assert.deepEqual(labBadges({ a: ok, b: ok, c: ok, d: ok, e: ok }, labs), ['lab1', 'lab5']);
  assert.deepEqual(labBadges({ a: full, b: full, c: full }, labs), ['lab1', 'labSharp']);
  assert.deepEqual(labBadges({ a: full, b: full, c: full, d: ok, e: ok, f: ok }, labs), ['lab1', 'lab5', 'labSharp', 'labAll']);
  // a lab that is not on this learner's way does not count
  assert.deepEqual(labBadges({ z: full }, labs), []);
  // advanced labs
  assert.deepEqual(labBadges({ a: ok }, labs, ['a', 'b']), ['lab1', 'labLeap']);
  assert.deepEqual(labBadges({ a: low }, labs, ['a']), []);
  assert.deepEqual(labBadges({ a: ok, b: ok, c: ok, d: ok, e: ok }, labs, ['a', 'b', 'c', 'd', 'e']), ['lab1', 'lab5', 'labLeap', 'labMaster']);
  assert.deepEqual(labBadges({ z: ok }, labs, ['z']), []);
  assert.deepEqual(standing({ a: full, b: low }, ['a', 'b', 'c']), { of: 3, passed: 1, tried: 2 });
  assert.deepEqual(standing(undefined, undefined), { of: 0, passed: 0, tried: 0 });
});

test('the advanced labs of a lesson open when its regular labs are passed', () => {
  const { hardOpen } = require('../core/labs');
  const labs = [{ id: 'a:0' }, { id: 'a:1' }, { id: 'a:2', hard: true }], ok = { right: 8, of: 10 }, low = { right: 5, of: 10 };
  assert.equal(hardOpen({}, labs), false);
  assert.equal(hardOpen({ 'a:0': ok }, labs), false);
  assert.equal(hardOpen({ 'a:0': ok, 'a:1': low }, labs), false);
  assert.equal(hardOpen({ 'a:0': ok, 'a:1': ok }, labs), true);
  assert.equal(hardOpen(undefined, undefined), true);
});

test('the result of cards says what was missed, where it belongs and why', () => {
  const cards = LABS.basics.tasks[2];
  assert.deepEqual(missed(cards, [1, 0], [1, 0]), []);
  assert.deepEqual(missed(cards, [1, 0], [2, 0]), [{ row: 1, ok: false, text: 'Grouping shoppers who buy alike, with no groups given: Unsupervised. There are no labels. The model finds the groups itself.' }]);
  // a card that ends its own sentence gets no colon
  assert.equal(missed(LABS.prompts.tasks[1], [0], [0])[0].text, '"Tell me about animals." Too vague. Which animals, how much, and for whom? It has to guess.');
});

test('words that a lesson never explains are explained in its lab', () => {
  const { CONCEPTS } = require('../concepts'), { IDEAS } = require('../courses');
  const textOf = (o) => (typeof o === 'string' ? o : o && typeof o === 'object' ? Object.values(o).map(textOf).join(' ') : '');
  const TERMS = ['supervised', 'unsupervised', 'reinforcement', 'loss', 'learning rate', 'leak', 'overfitting', 'underfitting', 'stale', 'probability', 'autoencoder', 'convolutional', 'recurrent', 'transformer', 'validation', 'feature', 'baseline', 'bias', 'flag', 'scikit-learn', 'pandas', 'pytorch', 'git', 'accuracy'];
  for (const [key, lab] of Object.entries(LABS)) {
    const lesson = textOf(IDEAS[key] || CONCEPTS[key]).toLowerCase();
    assert.ok(lesson.length > 500, key);
    for (const task of lab.tasks) {
      const facts = (task.facts || []).join(' ').toLowerCase();
      for (const fact of task.facts || []) assert.ok(fact.length <= 130, fact);
      const asked = textOf([task.ask, task.bins, (task.cards || []).map((card) => card.text), task.steps]).toLowerCase();
      for (const term of TERMS) if (new RegExp(`\\b${term}`).test(asked)) assert.ok(new RegExp(`\\b${term}`).test(lesson) || facts.includes(term), `${key}, ${task.title}: "${term}" is never explained`);
    }
  }
});

test('full marks can be reached in every lab that is worked out: a line, a rate and a mix that get everything right', () => {
  const { GATES, HEIGHTS, RATES, TILTS, balanceScore, descend, gateScore, heightOf, lineRight, teachScore, tiltOf, tuneScore } = require('../core/handsOn');
  const steps = (n) => Array.from({ length: n }, (_, k) => k);
  let seen = 0;
  for (const key of Object.keys(LABS)) for (const task of labsOf(key)) {
    // the line that parts the dots it is set on: with some of these, every new dot is right as well
    if (task.kind === 'line') { seen++; assert.ok(steps(TILTS).some((t) => steps(HEIGHTS).some((h) => [task.train, task.test].every((dots) => lineRight(dots, tiltOf(t), heightOf(h)) === dots.length))), task.title); }
    if (task.kind === 'tune') { seen++; assert.ok(RATES.some((rate) => { const score = tuneScore(descend(rate)); return score.right === score.of; }), task.title); }
    if (task.kind === 'balance') { seen++; assert.ok(steps(task.budget + 1).some((n) => { const score = balanceScore(task, n); return score.right === score.of; }), task.title); }
    if (task.kind === 'gate') { seen++; assert.ok(steps(GATES).some((n) => gateScore(task, n).right === 10), task.title); }
    if (task.kind === 'teach') { seen++; const score = teachScore(task, task.items.map((item) => item.label)); assert.equal(score.right, score.of, task.title); }
  }
  assert.ok(seen >= 5);
});
