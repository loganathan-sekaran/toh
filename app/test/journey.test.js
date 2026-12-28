const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { BADGES, EMPTY, clock, dayBefore, dayName, deserved, POINTS, RANKS, answered, award, bestDay, isPaid, lastDays, longest, rank, reminders, rows, total, share, streak, toggleMark } = require('../core/journey');
const { LESSONS, LEVELS } = require('../path');
const { PRACTICE, buildMix } = require('../practice');

const NOW = new Date(2026, 11, 26, 10, 30);
const row = (...ago) => Object.fromEntries(ago.map((n) => [dayName(dayBefore(NOW, n)), 1]));

test('a streak counts days in a row, and today may still be open', () => {
  assert.equal(streak({}, NOW), 0);
  assert.equal(streak(row(0), NOW), 1);
  assert.equal(streak(row(1, 2, 3), NOW), 3); // nothing yet today: not lost
  assert.equal(streak(row(0, 1, 2, 3), NOW), 4);
  assert.equal(streak(row(2, 3), NOW), 2); // yesterday was a rest day
  assert.equal(streak(row(3, 4), NOW), 0); // two days missed
  assert.equal(longest(row(0, 5, 6, 7, 8)), 4);
  assert.equal(longest({}), 0);
});

test('days are counted right across months, years and the days when clocks change', () => {
  for (const start of [new Date(2027, 0, 2, 0, 5), new Date(2026, 2, 30, 23, 55), new Date(2026, 9, 26, 0, 1), new Date(2028, 2, 1, 12)]) {
    const days = Object.fromEntries(Array.from({ length: 40 }, (_, i) => [dayName(dayBefore(start, i)), 1]));
    assert.equal(Object.keys(days).length, 40);
    assert.equal(streak(days, start), 40);
    assert.equal(longest(days), 40);
  }
  const week = lastDays(row(0, 2), NOW, 7);
  assert.deepEqual(week.map((d) => d.done), [false, false, false, false, true, false, true]);
  assert.ok(week[6].today && !week[5].today);
});

test('a lesson is half its ideas and half its quiz, and full only when both are done', () => {
  assert.equal(share('maze', 6, EMPTY, {}), 0);
  assert.equal(share('maze', 6, { ...EMPTY, heard: { maze: 3 } }, {}), 0.25);
  assert.equal(share('maze', 6, { ...EMPTY, heard: { maze: 6 } }, { maze: { right: 5, of: 6 } }), 1);
  assert.ok(share('maze', 6, { ...EMPTY, heard: { maze: 6 } }, { maze: { right: 4, of: 6 } }) < 1);
});

test('every badge can be earned, is described, and has its picture', () => {
  assert.equal(new Set(BADGES.map((b) => b.id)).size, BADGES.length);
  for (const b of BADGES) assert.ok(b.name && b.how.endsWith('.') && fs.existsSync(path.join(__dirname, '..', 'assets', 'badges', `${b.id}.png`)), b.id);
  LEVELS.forEach((_, i) => assert.ok(BADGES.some((b) => b.id === `level${i}`), `level ${i}`));
  assert.deepEqual(deserved(EMPTY, {}, LESSONS), []);
  assert.deepEqual(deserved(EMPTY, { maze: { right: 2, of: 6 } }, LESSONS), ['first']);
  assert.ok(deserved({ ...EMPTY, days: row(10, 11, 12) }, {}, LESSONS).includes('streak3'), 'a broken streak still counts');
  const everything = Object.fromEntries(LESSONS.map((l) => [l.key, { right: 6, of: 6 }]));
  // every challenge quiz passed, on three days in a row, with the stricter rule switched on
  const challenges = { best: Object.fromEntries(LESSONS.map((l) => [l.key, { right: 5, of: 5 }])), days: row(1, 2, 3) };
  const all = deserved({ ...EMPTY, days: row(...Array.from({ length: 30 }, (_, i) => i)), made: true, marks: [1, 2, 3, 4, 5].map((idea) => ({ lesson: 'maze', idea })) }, everything, LESSONS.map((l) => ({ ...l, hard: true })), { labs: { best: { a: { right: 9, of: 9 }, b: { right: 9, of: 9 }, c: { right: 9, of: 9 }, d: { right: 8, of: 9 }, e: { right: 8, of: 9 } }, ids: ['a', 'b', 'c', 'd', 'e'], hard: ['a', 'b', 'c', 'd', 'e'] }, challenges, need: 2 });
  assert.deepEqual(all, BADGES.map((b) => b.id));
  const one = { ...everything }; delete one.maze;
  assert.ok(!deserved(EMPTY, one, LESSONS).some((id) => id === 'level4' || id === 'all'));
});

test('bookmarks go on and off, newest first', () => {
  const a = { lesson: 'maze', idea: 1 }, b = { lesson: 'maze', idea: 2 };
  assert.deepEqual(toggleMark(toggleMark([], a), b), [b, a]);
  assert.deepEqual(toggleMark([b, a], { ...a }), [b]);
});

test('reminders: one a day, never after learning or in the past, and they end', () => {
  const at = 18 * 60, plan = reminders({}, NOW, at);
  assert.equal(plan.length, 14);
  assert.equal(dayName(plan[0].at), dayName(NOW));
  plan.forEach((r, i) => { assert.ok(r.at > NOW && r.at.getHours() === 18 && r.title && r.body); if (i) assert.notEqual(dayName(r.at), dayName(plan[i - 1].at)); });
  assert.notEqual(dayName(reminders({}, NOW, 9 * 60)[0].at), dayName(NOW), 'nine o\'clock has passed');
  const after = reminders(row(0, 1), NOW, at);
  assert.equal(dayName(after[0].at), dayName(dayBefore(NOW, -1)), 'learned today, so the first is tomorrow');
  assert.match(after[0].title, /2-day streak/);
  assert.match(reminders(row(1, 2, 3), NOW, at)[0].title, /3-day streak/);
  assert.equal([...after.slice(1), ...reminders({}, NOW, at)].filter((r) => /Keep your/.test(r.title)).length, 0, 'no talk of a streak that is gone by then');
  assert.equal(clock(9 * 60 + 30), '09:30');
});

test('rest days: one missed day in seven is forgiven, two in a row or two in a week are not', () => {
  assert.equal(streak(row(0, 1, 3, 4), NOW), 4);
  assert.deepEqual([...rows(row(0, 1, 3, 4), NOW).rested], [dayName(dayBefore(NOW, 2))]);
  assert.equal(streak(row(0, 1, 4, 5), NOW), 2);
  assert.equal(streak(row(0, 2, 4, 5), NOW), 1, 'the second gap comes too soon');
  assert.equal(streak(row(0, 1, 2, 3, 4, 5, 6, 8, 9), NOW), 9);
  assert.equal(rows(row(0, 1, 3, 4), NOW).best, 4);
  // what counts today does not change tomorrow
  const days = row(0, 1, 2, 4, 5, 6, 7, 8, 9, 12, 13);
  for (let n = 9; n > 0; n--) { const a = rows(Object.fromEntries(Object.entries(days).filter(([d]) => d <= dayName(dayBefore(NOW, n)))), dayBefore(NOW, n)); assert.equal(a.now, rows(days, dayBefore(NOW, n)).now); }
});

test('points add up by day, and what pays once a day pays once a day', () => {
  let j = award(EMPTY, POINTS.right, '2026-12-25', 'maze-3');
  j = award(j, POINTS.right, '2026-12-25', 'maze-3');
  assert.deepEqual(j.points, { '2026-12-25': 10 });
  j = award(award(j, POINTS.right, '2026-12-26', 'maze-3'), POINTS.idea, '2026-12-26');
  assert.ok(isPaid(j, 'maze-3', '2026-12-26') && total(j.points) === 20 && bestDay(j.points) === 10);
  assert.equal(award(j, 0, '2026-12-26'), j);
  assert.deepEqual(EMPTY.points, {}, 'the empty journey is never changed');
  assert.equal(bestDay({}), 0);
});

test('ranks go up with the points and end at the top', () => {
  assert.deepEqual(RANKS.map(([n]) => rank(n).name), RANKS.map(([, name]) => name));
  assert.deepEqual([rank(0).missing, rank(99).name, rank(150).share], [100, 'Newcomer', 0.25]);
  assert.ok(rank(9999).next === null && rank(9999).share === 1);
});

test('the daily mix brings back what was missed, until it is right', () => {
  const from = { lesson: 'maze', index: 2 };
  let missed = answered([], from, false);
  assert.deepEqual(answered(missed, from, false), [from], 'once on the list, however often it is missed');
  missed = [from, { lesson: 'digits', index: 0 }, { lesson: 'gone', index: 1 }, { lesson: 'maze', index: 999 }];
  for (let k = 0; k < 40; k++) {
    const mix = buildMix(missed, ['maze', 'digits', 'gone']);
    assert.equal(mix.length, 6);
    assert.equal(new Set(mix.map((q) => `${q.from.lesson}-${q.from.index}`)).size, 6);
    assert.equal(mix.filter((q) => q.again).length, 2);
    assert.ok(mix.every((q) => PRACTICE[q.from.lesson][q.from.index] && q.options.filter((o) => o.right).length === 1));
  }
  assert.equal(buildMix([], ['basics']).length, 6);
  assert.deepEqual(answered(missed, from, true).length, 3);
});

test('the name goes where someone is spoken to, and nothing breaks without one', () => {
  const { calledOf, tidy, withName } = require('../core/names');
  assert.equal(calledOf({ name: '  Asha   Rao ', title: 'Dr' }), 'Dr Asha Rao');
  assert.equal(calledOf({ name: 'Asha', title: '' }), 'Asha');
  const { TITLES } = require('../core/names');
  assert.deepEqual(TITLES['For kids'], ['Master', 'Miss', 'Junior']);
  for (const title of Object.values(TITLES).flat()) assert.equal(calledOf({ name: 'Asha', title }), `${title} Asha`);
  assert.equal(calledOf({ name: ' ', title: 'Dr' }), '', 'a title alone is no name');
  assert.equal(calledOf({}), '');
  assert.equal(tidy('x'.repeat(50)).length, 30);
  assert.equal(withName('Correct. Well done.', 'Asha'), 'Correct, Asha. Well done.');
  assert.equal(withName('Who do you want to play against?', 'Prof. Rao'), 'Who do you want to play against, Prof. Rao?');
  assert.equal(withName('It did it!', "$& O'Neil"), "It did it, $& O'Neil!");
  assert.equal(withName('Correct.', ''), 'Correct.');
  const plan = reminders({}, NOW, 18 * 60, 'Asha');
  assert.ok(plan.length > 0 && plan.every((r) => r.title.startsWith('Asha: ') && r.body));
  assert.ok(reminders({}, NOW, 18 * 60).every((r) => !r.title.includes(': ')));
});

test('going over something again pays half, once a day', () => {
  const { award, half, total, worth, EMPTY: none, POINTS: P } = require('../core/journey');
  let j = award(none, P.right, '2026-01-01', 'maze-1');
  assert.equal(total(j.points), P.right);
  assert.equal(award(j, P.right, '2026-01-01', 'maze-1'), j, 'not twice on one day');
  assert.equal(worth(j, P.right, '2026-01-02', 'maze-1'), half(P.right));
  j = award(j, P.right, '2026-01-02', 'maze-1');
  assert.equal(total(j.points), P.right + half(P.right));
  assert.equal(worth(j, P.right, '2026-01-02', 'maze-2'), P.right, 'something new pays in full');
  const { ever, ...old } = none; // saved before this was counted
  assert.equal(total(award(old, 10, '2026-01-01', 'x').points), 10);
});

test('after a quiz the way goes on with the next lesson that is not passed', () => {
  const { nextAfter, wayFor } = require('../path');
  const way = wayFor({ grade: 'none', part: 0 }), keys = way.lessons.map((l) => l.key), full = { right: 6, of: 6 };
  assert.equal(nextAfter(way, keys[0], {}).key, keys[1]);
  assert.equal(nextAfter(way, keys[0], { [way.key(keys[1])]: full }).key, keys[2], 'a passed one is left out');
  assert.equal(nextAfter(way, keys[keys.length - 1], { [way.key(keys[0])]: full }).key, keys[1], 'after the last, one that was left out');
  assert.equal(nextAfter(way, keys[0], Object.fromEntries(keys.map((k) => [way.key(k), full]))), null);
});

test('the place inside a lesson is kept for each lesson, and forgotten when it was read to the end', () => {
  const { placed, unplaced, placeOf, EMPTY: none } = require('../core/journey');
  let j = placed(none, 'maze', 2, 3);
  assert.deepEqual(placeOf(j, 'maze', 6), { idea: 2, line: 3 });
  assert.equal(placed(j, 'maze', 2, 3), j, 'nothing changes, nothing is written');
  assert.deepEqual(placeOf(j, 'line', 6), { idea: 0, line: 0 }, 'another lesson begins at its beginning');
  assert.deepEqual(placeOf(j, 'maze', 2), { idea: 0, line: 0 }, 'a place beyond a shorter lesson is not used');
  assert.deepEqual(placeOf({ ...none, places: { maze: { idea: 'x' } } }, 'maze', 6), { idea: 0, line: 0 });
  const { places, ...old } = none; // saved before places were kept
  assert.deepEqual(placeOf(old, 'maze', 6), { idea: 0, line: 0 });
  assert.deepEqual(placeOf(placed(old, 'maze', 1, 0), 'maze', 6), { idea: 1, line: 0 });
  j = unplaced(placed(j, 'line', 1, 1), 'maze');
  assert.deepEqual(j.places, { line: { idea: 1, line: 1 } });
  assert.equal(unplaced(j, 'maze'), j);
});

test('a lesson left in its quiz is remembered, and forgotten when the quiz is left or done', () => {
  const { quizzing, inQuiz } = require('../core/journey');
  const none = {};
  assert.equal(inQuiz(none, 'basics'), false);
  const open = quizzing(none, 'basics', true);
  assert.equal(inQuiz(open, 'basics'), true);
  assert.equal(inQuiz(open, 'maze'), false);
  assert.equal(quizzing(open, 'basics', true), open); // nothing new to keep
  const two = quizzing(open, 'maze', true), closed = quizzing(two, 'basics', false);
  assert.deepEqual(closed.quizzing, { maze: true });
  assert.equal(quizzing(closed, 'basics', false), closed);
});

test('badges for stars, for the stricter rule and for challenge quizzes', () => {
  const { challenged, deserved, EMPTY } = require('../core/journey');
  const lessons = ['a', 'b', 'c', 'd', 'e', 'f'].map((key, i) => ({ key, level: 0, hard: i < 5 }));
  const has = (progress, more) => deserved({ ...EMPTY }, progress, lessons, more);
  const all = (right) => Object.fromEntries(lessons.map((l) => [l.key, { right, of: 6 }]));
  // three stars in five lessons
  assert.ok(!has({ a: { right: 6, of: 6 } }).includes('stars3'));
  assert.ok(has(all(6)).includes('stars3'));
  // the stricter rule counts only when it is switched on, and the stars are there
  assert.ok(!has(all(5), { need: 1 }).includes('strict'));
  assert.ok(has(all(5), { need: 2 }).includes('strict'));
  assert.ok(!has(all(5), { need: 3 }).includes('strict'));
  assert.ok(has(all(6), { need: 3 }).includes('strict'));
  // challenge quizzes: the first one passed, five of them, all that there are, and three days in a row
  let c = challenged(undefined, 'a', { right: 3, of: 5 }, '2026-12-01');
  assert.ok(!has({}, { challenges: c }).includes('challenge1')); // not passed
  c = challenged(c, 'a', { right: 4, of: 5 }, '2026-12-01');
  assert.deepEqual(c.best.a, { right: 4, of: 5 });
  assert.equal(c.days['2026-12-01'], 2);
  assert.ok(has({}, { challenges: c }).includes('challenge1'));
  c = challenged(c, 'a', { right: 2, of: 5 }, '2026-12-02');
  assert.deepEqual(c.best.a, { right: 4, of: 5 }); // a weaker one does not replace the best
  assert.ok(!has({}, { challenges: c }).includes('challengeDays'));
  for (const key of ['b', 'c', 'd']) c = challenged(c, key, { right: 5, of: 5 }, '2026-12-03');
  assert.ok(has({}, { challenges: c }).includes('challengeDays')); // the 1st, 2nd and 3rd
  assert.ok(!has({}, { challenges: c }).includes('challenge5'));
  c = challenged(c, 'e', { right: 5, of: 5 }, '2026-12-09');
  assert.ok(has({}, { challenges: c }).includes('challenge5'));
  assert.ok(has({}, { challenges: c }).includes('challengeAll')); // "f" has no challenge quiz
  assert.ok(!has({}, {}).includes('challengeAll'));
});
