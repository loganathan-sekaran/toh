// The learner's way through the app: how far each lesson is, the days in a row, the badges and
// when to send a reminder. Plain functions on stored data, so they can be tested.
//
//   journey  { days: { '2026-12-26': 2 }, heard: { maze: 4 }, last: { lesson, idea }, marks: [...], earned: { id: day } }
//   progress { maze: { right: 5, of: 6 } }        the best quiz of each lesson
const EMPTY = { days: {}, heard: {}, last: null, marks: [], earned: {} };

// A day is named by the clock on the learner's wall, not by world time.
const two = (n) => String(n).padStart(2, '0');
const dayName = (date) => `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())}`;
// Counted from noon, so that days with 23 or 25 hours do no harm.
const dayBefore = (date, n = 1) => new Date(date.getFullYear(), date.getMonth(), date.getDate() - n, 12);

// Days in a row up to today. Today may still be empty: the row is not broken until it is over.
function streak(days, now) {
  let n = 0, at = days[dayName(now)] ? now : dayBefore(now);
  while (days[dayName(at)]) { n++; at = dayBefore(at); }
  return n;
}
function longest(days) {
  let best = 0;
  for (const name of Object.keys(days)) {
    const [y, m, d] = name.split('-').map(Number), start = new Date(y, m - 1, d, 12);
    if (days[dayName(dayBefore(start))]) continue; // counted from the first day of its row
    let n = 0; while (days[dayName(dayBefore(start, -n))]) n++;
    best = Math.max(best, n);
  }
  return best;
}
// The last `count` days, oldest first.
const lastDays = (days, now, count) => Array.from({ length: count }, (_, i) => { const at = dayBefore(now, count - 1 - i); return { name: dayName(at), date: at, done: !!days[dayName(at)], today: i === count - 1 }; });

const PASS = 5 / 6;
const passed = (best) => !!best && best.right / best.of >= PASS - 1e-9;
// How far one lesson is, from 0 to 1: half for hearing its ideas, half for its quiz.
function share(lesson, ideas, journey, progress) {
  const heard = Math.min(1, (journey.heard[lesson] || 0) / ideas), best = progress[lesson];
  return 0.5 * heard + (passed(best) ? 0.5 : best ? 0.5 * Math.min(0.8, best.right / best.of) : 0);
}

const BADGES = [
  { id: 'first', name: 'First step', how: 'Finish your first quiz.' },
  { id: 'perfect', name: 'Full marks', how: 'Get every answer of a quiz right.' },
  { id: 'streak3', name: 'Three in a row', how: 'Learn on 3 days in a row.' },
  { id: 'streak7', name: 'A whole week', how: 'Learn on 7 days in a row.' },
  { id: 'streak30', name: 'A whole month', how: 'Learn on 30 days in a row.' },
  { id: 'level0', name: 'Ready to go', how: 'Finish both classes under "Start here".' },
  { id: 'level1', name: 'First models', how: 'Finish level 1.' },
  { id: 'level2', name: 'Picture reader', how: 'Finish level 2.' },
  { id: 'level3', name: 'Word wizard', how: 'Finish level 3.' },
  { id: 'level4', name: 'Puzzle solver', how: 'Finish level 4.' },
  { id: 'level5', name: 'Creator', how: 'Finish level 5.' },
  { id: 'level6', name: 'Chatbot expert', how: 'Finish level 6.' },
  { id: 'maker', name: 'Maker', how: 'Build a working model in the Lab.' },
  { id: 'reader', name: 'Collector', how: 'Bookmark 5 ideas.' },
  { id: 'all', name: 'Professor', how: 'Finish every lesson.' },
];
// Which badges the stored data deserves. `lessons` is [{ key, level }].
function deserved(journey, progress, lessons) {
  const got = new Set(), best = longest(journey.days), done = (l) => passed(progress[l.key]);
  if (Object.keys(progress).length) got.add('first');
  if (Object.values(progress).some((b) => b.right === b.of)) got.add('perfect');
  for (const n of [3, 7, 30]) if (best >= n) got.add(`streak${n}`);
  for (const level of new Set(lessons.map((l) => l.level))) if (lessons.filter((l) => l.level === level).every(done)) got.add(`level${level}`);
  if (journey.made) got.add('maker');
  if (journey.marks.length >= 5) got.add('reader');
  if (lessons.every(done)) got.add('all');
  return BADGES.filter((b) => got.has(b.id)).map((b) => b.id);
}

const sameMark = (a, b) => a.lesson === b.lesson && a.idea === b.idea;
const toggleMark = (marks, mark) => (marks.some((m) => sameMark(m, mark)) ? marks.filter((m) => !sameMark(m, mark)) : [mark, ...marks]);

// The next reminders, one a day at `minutes` after midnight. None on a day that already had
// some learning, and they stop after two weeks, so nobody is nagged for ever.
const DAYS_AHEAD = 14;
function reminders(days, now, minutes) {
  const out = [], row = streak(days, now);
  for (let i = 0; i < DAYS_AHEAD; i++) {
    const at = new Date(now.getFullYear(), now.getMonth(), now.getDate() + i, Math.floor(minutes / 60), minutes % 60);
    if (at <= now || (i === 0 && days[dayName(now)])) continue;
    // The row is only still alive on the first day that has no learning yet.
    const alive = row > 0 && (days[dayName(now)] ? i === 1 : i === 0);
    out.push({ at, ...(alive ? { title: `Keep your ${row}-day streak`, body: 'One idea or one quiz is enough for today.' } : TEXTS[i % TEXTS.length]) });
  }
  return out;
}
const TEXTS = [
  { title: 'Five minutes with the Professor?', body: 'Your next idea is waiting.' },
  { title: 'What will the machine learn today?', body: 'Pick up where you left off.' },
  { title: 'A quick quiz?', body: 'Six questions, mixed afresh.' },
  { title: 'Start a new streak', body: 'One idea today is a fine beginning.' },
];
const clock = (minutes) => `${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;

module.exports = { EMPTY, BADGES, clock, dayBefore, dayName, deserved, lastDays, longest, passed, reminders, sameMark, share, streak, toggleMark };
