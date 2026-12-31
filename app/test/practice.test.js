const test = require('node:test');
const assert = require('node:assert');
const { PRACTICE, buildRound } = require('../practice');
const { CONCEPTS } = require('../concepts');
const { seededRandom } = require('../core/nn');
const { CLASSES, LEVELS, TEST, carry, choiceName, gradeOf, isEasy, keyFor, placement, questionsIn, startAt, testLessons, hasWords } = require('../classes');
const { buildTest } = require('../practice');
const { LESSONS, wayFor } = require('../path');

// A repeatable stream of "random" numbers that spreads evenly over 0 to 1 from the first
// number on, so that a few hundred streams reach every value a question can be made with.
const stream = (seed) => { let i = 0; return () => { i++; return (seed * 0.6180339887 * i + i * i * 0.7548776662) % 1; }; };

function check(question, lesson) {
  assert.ok(/\?( [^a-z]+)?$/.test(question.ask) || question.ask.includes('? '), question.ask);
  assert.equal(question.options.length, 4, `${question.ask}: four choices, A to D`);
  assert.equal(question.options.filter((o) => o.right).length, 1, `${question.ask}: exactly one right answer`);
  assert.equal(new Set(question.options.map((o) => o.text)).size, question.options.length, `${question.ask}: no two choices alike`);
  for (const option of question.options) assert.ok(option.text.length > 0 && option.why.length >= 8, `${question.ask}: every choice explains itself`);
  assert.ok((question.idea === null && lesson.includes('@')) || CONCEPTS[lesson].some((k) => k.term === question.idea), `${question.ask}: "${question.idea}" is an idea of this lesson`);
}

test('every lesson with ideas has practice questions, and every question is sound', () => {
  assert.deepEqual(Object.keys(PRACTICE).sort(), Object.keys(CONCEPTS).sort());
  for (const [lesson, bank] of Object.entries(PRACTICE)) {
    assert.ok(bank.length >= questionsIn(gradeOf(lesson)), lesson);
    for (const item of bank) {
      if (typeof item !== 'function') { check(item, lesson); continue; }
      // made-up numbers must always give a sound question, whatever numbers come up
      const seen = new Set();
      for (let seed = 1; seed <= (lesson.includes('@') && !lesson.startsWith('school') ? 40 : 600); seed++) { const question = item(stream(seed)); check(question, lesson); seen.add(question.ask); }
      assert.ok(seen.size >= 2, `${[...seen][0]}: the numbers really vary`);
    }
  }
});

test('a round is mixed afresh each time', () => {
  for (const lesson of Object.keys(PRACTICE)) {
    const size = questionsIn(gradeOf(lesson)), rounds = [1, 2, 3, 4, 5, 6].map((seed) => buildRound(lesson, stream(seed)));
    for (const round of rounds) {
      assert.equal(round.length, size, lesson);
      assert.equal(new Set(round.map((q) => q.ask)).size, size, `${lesson}: no question twice in a round`);
    }
    assert.ok(new Set(rounds.map((r) => r.map((q) => q.ask).join('|'))).size > 3, `${lesson}: the order changes`);
    const where = [...rounds, buildRound(lesson, stream(7)), buildRound(lesson, stream(8))].flatMap((r) => r.map((q) => q.options.findIndex((o) => o.right)));
    assert.ok(new Set(where).size >= 3, `${lesson}: the right answer moves around`);
  }
});

test('every answer of a question turns up in each of the places A to D, the one written last too', () => {
  // The choices are written down with the right one first and the newest wrong one last. When a
  // question is asked they are mixed, so that neither can be told by its place.
  for (const lesson of ['basics', 'data', 'line', 'basics@3', 'school@8']) {
    const written = PRACTICE[lesson].map((item) => (typeof item === 'function' ? null : item.options.map((o) => o.text)));
    const places = written.map(() => [new Set(), new Set(), new Set(), new Set()]);
    for (let seed = 1; seed <= 400; seed++) {
      for (const asked of buildRound(lesson, stream(seed), PRACTICE[lesson].length)) {
        const texts = written[asked.from.index];
        if (texts) asked.options.forEach((option, place) => places[asked.from.index][texts.indexOf(option.text)].add(place));
      }
    }
    places.forEach((byChoice, index) => { if (written[index]) byChoice.forEach((seen, choice) => assert.equal(seen.size, 4, `${lesson}, question ${index + 1}, choice ${choice + 1} as written: seen in ${seen.size} places`)); });
  }
});

test('the length of an answer does not give it away', () => {
  // With four answers, the right one would be the longest of them in one question out of four by
  // chance. It must not be so much more often, and not the shortest much more often either.
  const written = [...new Set(Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function'))];
  const size = (o) => o.text.length, rightOf = (q) => q.options.find((o) => o.right), others = (q) => q.options.filter((o) => !o.right).map(size);
  const longest = written.filter((q) => size(rightOf(q)) > Math.max(...others(q))).length, shortest = written.filter((q) => size(rightOf(q)) < Math.min(...others(q))).length;
  assert.ok(longest / written.length <= 0.3, `the right answer is the longest in ${longest} of ${written.length} questions`);
  assert.ok(shortest / written.length <= 0.3, `the right answer is the shortest in ${shortest} of ${written.length} questions`);
});

test('the starting test and what follows from it', () => {
  // the rating pitches the test, and the result chooses where to begin
  assert.equal(placement(0, 0, 5), 0);
  assert.equal(placement(2, 5, 5), 1, 'a perfect test after a low rating');
  assert.equal(placement(5, 4, 5), 1);
  assert.equal(placement(9, 5, 5), 2);
  assert.equal(placement(9, 3, 5), 1);
  assert.equal(placement(10, 1, 5), 0, 'a high rating alone is not enough');
  for (const grade of [...CLASSES, 'none', 'depth']) {
    const { lessons } = wayFor({ grade, part: 0 });
    let before = -1;
    for (const part of [0, 1, 2]) { const at = startAt(part, lessons); assert.ok(at > before && lessons[at], grade); before = at; }
    for (let rating = 0; rating <= 10; rating++) {
      const own = ['none', 'depth'].includes(grade) ? null : keyFor('school', grade);
      const test = buildTest(testLessons(rating, lessons).map((l) => keyFor(l.key, grade)), TEST(grade), own, stream(rating + 1));
      assert.equal(test.length, TEST(grade), `${grade}, ${rating}`);
      assert.equal(new Set(test.map((x) => `${x.from.lesson}-${x.from.index}`)).size, test.length, 'nothing asked twice');
      if (own) assert.ok(test.some((x) => x.from.lesson === own), 'the maths of the class is part of it');
    }
  }
});

test('the way grows from class to class', () => {
  let before = [];
  for (const grade of CLASSES) {
    const { lessons, later, levels, spare } = wayFor({ grade, part: 0 }), keys = lessons.map((l) => l.key);
    assert.ok(before.every((k) => keys.includes(k) || spare.includes(k)), grade); // only what their own maths lesson says goes
    assert.equal(lessons.length + later.length, LESSONS.filter((l) => hasWords(l.key, grade)).length + 1, grade); // each lesson that has words for the class, and the lesson of the class itself
    if (isEasy(grade)) assert.ok(LESSONS.some((l) => !hasWords(l.key, grade)), grade); // the youngest have no words for some
    for (const l of [...lessons, ...later]) assert.ok(l.name && l.about && levels[l.level], `${grade}: ${l.key}`);
    before = keys;
  }
  assert.equal(before.length, LESSONS.length); // the lesson of the class more, "Numbers you need" less
  assert.equal(isEasy('5'), true); assert.equal(isEasy('6'), false);
});

test('five levels of knowledge, for learners of any age', () => {
  assert.equal(LEVELS.length, 5);
  const ratings = LEVELS.map((l) => l.rating);
  assert.deepEqual(ratings, [...ratings].sort((a, b) => a - b));
  // nobody is asked about school: all lessons are on the way, in the full text
  for (const l of LEVELS) { const way = wayFor({ grade: l.set, part: 0 }); assert.equal(way.lessons.length, LESSONS.length); assert.equal(way.later.length, 0); assert.ok(!way.easy && way.lessons.every((x) => x.key !== 'school' && CONCEPTS[way.key(x.key)] && PRACTICE[way.key(x.key)])); }
  assert.equal(CONCEPTS['maze@depth'].length, CONCEPTS.maze.length + 2);
  assert.equal(choiceName({ grade: 'none', level: 'some' }), 'I have some experience');
  assert.equal(choiceName({ grade: '7', level: 'child' }), 'Age 12');
  // going deeper keeps what was done, and a class keeps to itself
  const kept = { maze: 1, line: 2, 'line@depth': 3, 'maze@7': 4 };
  assert.deepEqual(carry(kept, 'none', 'depth'), { 'maze@depth': 1 });
  assert.deepEqual(carry({ maze: { right: 6, of: 6 } }, 'none', 'depth'), { 'maze@depth': { right: 6, of: 6, carried: true } });
  assert.deepEqual(carry(kept, 'depth', 'none'), {});
  assert.deepEqual(carry(kept, '7', 'none'), {});
});

test('four certificates, each for more lessons than the one before', () => {
  const { CERTIFICATES, standing } = require('../core/certificates');
  const { certifiable } = require('../path');
  assert.deepEqual(CERTIFICATES.map((x) => x.name), ['Beginner completion', 'Intermediate completion', 'Advanced completion', 'Expert completion']);
  const at = (grade, results) => { const way = wayFor({ grade, part: 0 }), [lessons, deep] = certifiable(way); return standing(lessons, Object.fromEntries(lessons.map((l) => [l.key, results(l)]).filter(([, r]) => r)), deep); };
  const reached = (list) => list.filter((x) => x.reached).map((x) => x.id), pass = { right: 5, of: 6 }, full = { right: 6, of: 6 };
  assert.deepEqual(reached(at('none', () => null)), []);
  assert.deepEqual(reached(at('none', (l) => (l.level === 0 ? pass : null))), [], 'the first two lessons are not enough');
  assert.deepEqual(reached(at('none', (l) => (l.level <= 1 ? pass : null))), ['beginner']);
  assert.deepEqual(reached(at('none', (l) => (l.level === 3 ? pass : null))), [], 'the earlier lessons count as well');
  assert.deepEqual(reached(at('none', () => full)), ['beginner', 'intermediate', 'advanced'], 'the plain lessons do not make an expert');
  assert.deepEqual(reached(at('depth', () => pass)).length, 3);
  assert.deepEqual(reached(at('depth', () => ({ ...full, carried: true }))).length, 3);
  assert.deepEqual(reached(at('depth', () => full)).length, 4);
  const needs = at('none', () => null).map((x) => x.need);
  const upTo = (level) => LESSONS.filter((l) => l.level <= level).length;
  assert.deepEqual(needs, [upTo(1), upTo(3), upTo(6), upTo(6)]); // the lessons of level 7 are not needed for a certificate
  assert.ok(upTo(1) >= 8 && upTo(6) < LESSONS.length);
  for (const grade of CLASSES) { const list = at(grade, () => ({ right: 3, of: 3 })); assert.ok(list.length >= 2 && list.every((x) => x.reached && x.need > 0), grade); }
});

test('"Your turn" opens with its own level, not before', () => {
  const { TURNS, openTurns } = require('../core/turns');
  const { KINDS } = require('../core/lab');
  assert.deepEqual(TURNS.map((x) => x.kind).sort(), Object.keys(KINDS).sort());
  const at = (part, heard, progress, made, grade = 'none') => { const way = wayFor({ grade, part }); return openTurns({ lessons: way.lessons.map((l) => ({ key: way.key(l.key), level: l.level, ideas: CONCEPTS[way.key(l.key)].length })), start: way.start }, heard, progress, made).map((x) => x.kind); };
  const pass = { right: 5, of: 6 }, fail = { right: 3, of: 6 };
  assert.deepEqual(at(0, {}, {}), [], 'nothing for someone who has just begun');
  assert.deepEqual(at(0, {}, { digits: pass }), [], 'half a level is not enough');
  assert.deepEqual(at(0, {}, { digits: pass, squeeze: pass }), ['pictures'], 'both tests passed');
  assert.deepEqual(at(0, {}, { digits: pass, squeeze: fail }), []);
  assert.deepEqual(at(0, { digits: CONCEPTS.digits.length, squeeze: CONCEPTS.squeeze.length }, {}), ['pictures'], 'all ideas learned');
  assert.deepEqual(at(0, { digits: CONCEPTS.digits.length - 1, squeeze: 99 }, {}), [], 'one idea is missing');
  assert.deepEqual(at(0, {}, { basics: pass, networks: pass, line: pass }), [], 'other levels open nothing');
  assert.deepEqual(at(2, {}, {}), ['pictures', 'sentences'], 'the starting test put them behind these levels');
  assert.deepEqual(at(0, {}, {}, ['maze']), ['maze'], 'what was made before stays');
  assert.deepEqual(at(0, {}, { 'digits@5': { right: 4, of: 5 } }, [], '5'), ['pictures']);
});

test('a question leads to the idea that really explains it', () => {
  const ask = (key, words) => PRACTICE[key].map((x) => (typeof x === 'function' ? x(() => 0.4) : x)).find((x) => x.ask.includes(words)), says = (key, words) => CONCEPTS[key].find((k) => k.term === ask(key, words).idea).say;
  // a learner was asked about "always guessing the average", and no idea of the lesson had said what that is for
  assert.match(says('line', 'Always saying the average'), /Always saying the average did just as well/);
  for (const words of ['Which first move is allowed', 'safe to leave the wolf', 'tries to take the']) assert.match(says('river', words), /the wolf eats the goat, and the goat eats the cabbage/, words);
  assert.match(says('mood', 'my train is late again'), /minus two for slow/);
  assert.match(says('squeeze', 'With 16 numbers'), /map/);
  assert.match(says('boundary', '98% on its own'), /around single dots/);
  assert.match(says('digits', 'After 600 corrections'), /learn them by heart/);
});

test('no wrong choice is explained as true after all', () => {
  const { CHALLENGE } = require('../practice');
  for (const [key, list] of [...Object.entries(PRACTICE), ...Object.entries(CHALLENGE)]) for (const x of list) {
    const question = typeof x === 'function' ? x(() => 0.4) : x;
    for (const o of question.options || []) if (!o.right) assert.ok(!/^(True|Right|Correct), |^That (is true|can happen),|[Hh]elps? a little\./.test(o.why || ''), `${key}: "${question.ask}" ${o.text} [${o.why}]`);
  }
});

test('how far off a guess is, is shown with a sold price, a guess and their difference before it is used', () => {
  // a learner could not tell what "60 thousand off" was the difference of
  const ideas = CONCEPTS.line, at = (term) => ideas.findIndex((i) => i.term === term), first = ideas[at('How far off is a guess?')].say;
  assert.match(first, /sold for[\s\S]*guessed[\s\S]*difference is/);
  assert.ok(ideas.slice(0, at('How far off is a guess?')).every((i) => !/ off\b/.test(i.say)));
  assert.ok(at('How far off is a guess?') < at('The guess to beat') && at('The guess to beat') < at('Did the size help?'));
  assert.equal((90 + 0 + 90) / 3, 60); assert.equal((60 + 10 + 20) / 3, 30); assert.equal(Math.round(Math.sqrt((10 ** 2 + 50 ** 2) / 2)), 36); // the sums in the texts
  // the questions with numbers drawn anew: the right answer is right, and no wrong one is the same
  for (let k = 0; k < 200; k++) for (const x of PRACTICE.line) if (typeof x === 'function') {
    const random = seededRandom(k + 1), { ask, options } = x(random), right = options.find((o) => o.right).text, n = (ask.match(/\d+/g) || []).map(Number);
    assert.equal(new Set(options.map((o) => o.text)).size, 4, ask);
    if (/^One house/.test(ask)) assert.equal(right, `${(Math.abs(n[0] - n[1]) + Math.abs(n[2] - n[3])) / 2} thousand`, ask);
    if (/for each of them/.test(ask)) assert.equal(right, `${(Math.abs(n[0] - n[3]) + Math.abs(n[1] - n[3]) + Math.abs(n[2] - n[3])) / 3} thousand`, ask);
  }
});
