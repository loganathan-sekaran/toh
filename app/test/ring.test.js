const test = require('node:test');
const assert = require('node:assert/strict');
const { complete, marksOf, ringOf, ringText } = require('../core/ring');

const labs = [{ id: 'a:0' }, { id: 'a:1' }, { id: 'a:2', hard: true }], ok = { right: 8, of: 10 }, low = { right: 3, of: 10 };
const states = (parts) => parts.map((p) => `${p.key} ${p.state}`).join(', ');

test('a lesson that was not begun has an empty ring, with a part for each thing to do', () => {
  assert.equal(states(ringOf({ ideas: 9, labs })), 'lesson none, quiz none, labs none');
  assert.equal(states(ringOf({ ideas: 9 })), 'lesson none, quiz none'); // a lesson without labs has two parts
  assert.equal(ringText(ringOf({ ideas: 9, labs })), 'lesson not begun, quiz not taken, labs not begun');
  assert.equal(complete(ringOf({ ideas: 9, labs })), false);
});

test('the lesson part fills with the ideas that were heard, and is done when the lesson was read to its end', () => {
  let ring = ringOf({ heard: 3, ideas: 9, labs });
  assert.equal(ring[0].state, 'going');
  assert.ok(Math.abs(ring[0].share - 1 / 3) < 0.01);
  // all ideas opened is not yet read to the end
  assert.equal(ringOf({ heard: 9, ideas: 9 })[0].state, 'going');
  ring = ringOf({ heard: 9, ideas: 9, read: true });
  assert.deepEqual([ring[0].state, ring[0].share], ['done', 1]);
  assert.equal(ringText(ring), 'lesson read, quiz not taken');
});

test('the quiz part: under way, taken without its stars, and done', () => {
  assert.equal(ringOf({ read: true, quizzing: true })[1].state, 'going');
  assert.equal(ringOf({ read: true, quiz: { right: 1, of: 6 } })[1].state, 'going'); // taken, but no star
  assert.equal(ringOf({ read: true, quiz: { right: 3, of: 6 }, need: 2 })[1].state, 'going'); // one star where two are asked
  assert.equal(ringOf({ read: true, quiz: { right: 3, of: 6 } })[1].state, 'done');
  assert.equal(ringOf({ read: true, quiz: { right: 1, of: 6 }, need: 0 })[1].state, 'done'); // nothing asked for: taken is done
  assert.equal(ringText(ringOf({ read: true, quizzing: true })), 'lesson read, quiz under way');
});

test('the labs part counts the regular labs: tried, some passed, all passed. The advanced lab is extra', () => {
  const base = { read: true, quiz: { right: 6, of: 6 }, labs };
  assert.equal(ringOf(base)[2].state, 'none');
  assert.equal(ringOf({ ...base, labBest: { 'a:0': low } })[2].state, 'going');
  const half = ringOf({ ...base, labBest: { 'a:0': ok } })[2];
  assert.deepEqual([half.state, half.share], ['going', 0.5]);
  const all = ringOf({ ...base, labBest: { 'a:0': ok, 'a:1': ok } });
  assert.equal(all[2].state, 'done');
  assert.equal(complete(all), true); // without the advanced lab
  assert.equal(ringText(all), 'lesson read, quiz done, labs done');
  assert.equal(ringOf({ ...base, labBest: { 'a:2': ok } })[2].state, 'none'); // only the advanced one was done
});

test('the marks go round clockwise, part after part, and light up as far as the part is done', () => {
  const marks = marksOf(ringOf({ heard: 3, ideas: 9, labs, quiz: { right: 6, of: 6 } }), 8);
  assert.equal(marks.length, 24);
  assert.deepEqual(marks.map((m) => m.part).filter((p, i, all) => p !== all[i - 1]), ['lesson', 'quiz', 'labs']);
  for (let i = 1; i < marks.length; i++) assert.ok(marks[i].angle > marks[i - 1].angle);
  assert.ok(marks[0].angle > 0 && marks[23].angle < 360);
  assert.equal(marks.filter((m) => m.part === 'lesson' && m.lit).length, 3); // a third of eight
  assert.equal(marks.filter((m) => m.part === 'quiz' && m.lit).length, 8);
  assert.equal(marks.filter((m) => m.part === 'labs' && m.lit).length, 0);
  // the lit marks of a part come first, without a hole
  const lesson = marks.filter((m) => m.part === 'lesson').map((m) => m.lit);
  assert.deepEqual(lesson, [true, true, true, false, false, false, false, false]);
  // under way always shows something, and never looks done
  assert.equal(marksOf(ringOf({ heard: 0, ideas: 9, quizzing: true }), 8).filter((m) => m.part === 'quiz' && m.lit).length >= 1, true);
  assert.equal(marksOf(ringOf({ heard: 9, ideas: 9 }), 8).filter((m) => m.part === 'lesson' && m.lit).length, 7);
  // two parts share the round
  assert.equal(marksOf(ringOf({ ideas: 9 }), 8).length, 16);
});

test('a lesson with a model has a part for its training, between the lesson and the quiz', () => {
  assert.equal(states(ringOf({ ideas: 9, trains: true })), 'lesson none, train none, quiz none');
  const ring = ringOf({ read: true, trains: true, quiz: { right: 6, of: 6 } });
  assert.equal(ringText(ring), 'lesson read, model not trained, quiz done');
  assert.equal(complete(ring), false);
  assert.equal(complete(ringOf({ read: true, trains: true, trained: true, quiz: { right: 6, of: 6 } })), true);
});
