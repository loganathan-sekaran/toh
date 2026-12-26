const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { BADGES, EMPTY, clock, dayBefore, dayName, deserved, lastDays, longest, reminders, share, streak, toggleMark } = require('../core/journey');
const { LESSONS, LEVELS } = require('../path');

const NOW = new Date(2026, 11, 26, 10, 30);
const row = (...ago) => Object.fromEntries(ago.map((n) => [dayName(dayBefore(NOW, n)), 1]));

test('a streak counts days in a row, and today may still be open', () => {
  assert.equal(streak({}, NOW), 0);
  assert.equal(streak(row(0), NOW), 1);
  assert.equal(streak(row(1, 2, 3), NOW), 3); // nothing yet today: not lost
  assert.equal(streak(row(0, 1, 2, 3), NOW), 4);
  assert.equal(streak(row(2, 3), NOW), 0); // yesterday was missed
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
  const all = deserved({ ...EMPTY, days: row(...Array.from({ length: 30 }, (_, i) => i)), made: true, marks: [1, 2, 3, 4, 5].map((idea) => ({ lesson: 'maze', idea })) }, everything, LESSONS);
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
