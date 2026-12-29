// The learner's way through the app: how far each lesson is, the days in a row, the badges and
// when to send a reminder. Plain functions on stored data, so they can be tested.
//
//   journey  { days: { '2026-12-26': 2 }, heard: { maze: 4 }, last: { lesson, idea }, marks: [...], earned: { id: day } }
//   points   in the journey: { '2026-12-26': 85 }, `missed`: questions to see again, `certified`: { certificate: day }
//   progress { maze: { right: 5, of: 6 } }        the best quiz of each lesson
const { needOf, starsOf } = require('./stars');
const EMPTY = { days: {}, heard: {}, last: null, marks: [], earned: {}, points: {}, paid: {}, ever: {}, places: {}, missed: [], certified: {}, intros: true };

// Every lesson got an introduction as its first idea. What was kept before that counts its ideas without
// it: a place, a bookmark, the furthest idea and the last one all move on by one. `intros` says that this
// was done, and a new journey needs nothing.
function introduced(journey) {
  if (!journey || journey.intros) return journey;
  const next = (list) => Object.fromEntries(Object.entries(list || {}).map(([lesson, place]) => [lesson, { ...place, idea: place.idea + 1 }]));
  return {
    ...journey, intros: true, places: next(journey.places),
    heard: Object.fromEntries(Object.entries(journey.heard || {}).map(([lesson, n]) => [lesson, n > 0 ? n + 1 : n])),
    marks: (journey.marks || []).map((mark) => ({ ...mark, idea: mark.idea + 1 })),
    last: journey.last && Number.isInteger(journey.last.idea) ? { ...journey.last, idea: journey.last.idea + 1 } : journey.last || null,
    ever: Object.fromEntries(Object.entries(journey.ever || {}).map(([name, v]) => [name.replace(/^(idea-.+-)(\d+)$/, (all, start, n) => start + (Number(n) + 1)), v])),
  };
}

// A day is named by the clock on the learner's wall, not by world time.
const two = (n) => String(n).padStart(2, '0');
const dayName = (date) => `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())}`;
// Counted from noon, so that days with 23 or 25 hours do no harm.
const dayBefore = (date, n = 1) => new Date(date.getFullYear(), date.getMonth(), date.getDate() - n, 12);

// Days in a row, with a rest day: one missed day in any seven does not end the row, though it
// does not count either. Walked from the first day forwards, so that what was true yesterday
// stays true today. Today may still be empty: the row is not lost until the day is over.
const REST_EVERY = 7;
function rows(days, now) {
  const names = Object.keys(days).filter((d) => days[d]).sort();
  const out = { now: 0, best: 0, rested: new Set() };
  if (names.length === 0) return out;
  const [y, m, d] = names[0].split('-').map(Number), today = dayName(now);
  let n = 0, sinceRest = REST_EVERY, restedYesterday = false;
  for (let at = new Date(y, m - 1, d, 12), k = 0; dayName(at) <= today && k < 5000; at = dayBefore(at, -1), k++) {
    const name = dayName(at);
    sinceRest++;
    if (days[name]) { n++; restedYesterday = false; } else if (name !== today) {
      if (n > 0 && !restedYesterday && sinceRest >= REST_EVERY) { out.rested.add(name); restedYesterday = true; sinceRest = 0; } else { n = 0; restedYesterday = false; }
    }
    out.best = Math.max(out.best, n);
  }
  out.now = n;
  return out;
}
const streak = (days, now) => rows(days, now).now;
const longest = (days, now = new Date(9999, 0, 1)) => { const last = Object.keys(days).sort().pop(); if (!last) return 0; const [y, m, d] = last.split('-').map(Number); return rows(days, new Date(Math.min(+now, +new Date(y, m - 1, d, 12)))).best; };

// ---- Points. They stand for effort, not for how good you are: that is what the quiz results say.
const POINTS = { idea: 5, right: 10, perfect: 20, training: 15, made: 30 };
const RANKS = [[0, 'Newcomer'], [100, 'Explorer'], [300, 'Trainer'], [700, 'Builder'], [1500, 'Expert'], [3000, 'Professor']];
const total = (points) => Object.values(points).reduce((a, b) => a + b, 0);
// The rank for a number of points, and how far it is to the next one, from 0 to 1.
function rank(sum) {
  let k = 0; while (k + 1 < RANKS.length && sum >= RANKS[k + 1][0]) k++;
  const next = RANKS[k + 1];
  return { name: RANKS[k][1], number: k + 1, next: next ? next[1] : null, missing: next ? next[0] - sum : 0, share: next ? (sum - RANKS[k][0]) / (next[0] - RANKS[k][0]) : 1 };
}
const bestDay = (points) => Math.max(0, ...Object.values(points));
// Where a lesson was left: { idea, line }, the page and the sentence on it (0 is its title). Kept for
// each lesson, so that it opens there again, also after the app was closed or updated.
const placed = (journey, lesson, idea, line) => { const old = (journey.places || {})[lesson]; return old && old.idea === idea && old.line === line ? journey : { ...journey, places: { ...journey.places, [lesson]: { idea, line } } }; };
// A lesson that was read to its end begins at the beginning next time.
const unplaced = (journey, lesson) => { if (!(journey.places || {})[lesson]) return journey; const { [lesson]: gone, ...places } = journey.places; return { ...journey, places }; };
const placeOf = (journey, lesson, ideas) => { const p = (journey.places || {})[lesson]; return p && Number.isInteger(p.idea) && p.idea >= 0 && p.idea < ideas ? { idea: p.idea, line: Math.max(0, p.line | 0) } : { idea: 0, line: 0 }; };

// Whether a lesson was left while its quiz was open. Then it opens with the quiz next time, from its
// first question: what was answered in a quiz that was left is not kept.
const quizzing = (journey, lesson, on) => { const was = !!(journey.quizzing || {})[lesson]; if (was === !!on) return journey; const { [lesson]: gone, ...rest } = journey.quizzing || {}; return { ...journey, quizzing: on ? { ...rest, [lesson]: true } : rest }; };
const inQuiz = (journey, lesson) => !!(journey.quizzing || {})[lesson];

// Adds points to a day. `once` names something that pays only once a day, such as a question. When it
// went better later on the same day, it pays what was still missing: `gave` is what it paid today. So a
// lab that is put right at once brings its lost points.
// On another day it pays in full again, however often it was done before: trying again is what clears up a
// lesson. Only reading an idea once more pays half. `ever` holds everything that has paid.
const half = (n) => Math.floor(n / 2);
const worth = (journey, n, day, once) => {
  if (!once) return n;
  const full = once.startsWith('idea-') && (journey.ever || {})[once] ? half(n) : n;
  return isPaid(journey, once, day) ? Math.max(0, full - ((journey.gave || {})[once] ?? full)) : full;
};
function award(journey, full, day, once) {
  const n = worth(journey, full, day, once);
  if (n === 0) return journey;
  const paid = Object.fromEntries(Object.entries(journey.paid).filter(([, d]) => d === day)); // yesterday's no longer matter
  const gave = Object.fromEntries(Object.entries(journey.gave || {}).filter(([name]) => paid[name]));
  return { ...journey, points: { ...journey.points, [day]: (journey.points[day] || 0) + n }, paid: once ? { ...paid, [once]: day } : paid, gave: once ? { ...gave, [once]: (gave[once] || 0) + n } : gave, ever: once ? { ...journey.ever, [once]: 1 } : journey.ever || {} };
}
const isPaid = (journey, once, day) => journey.paid[once] === day;
const askKey = (from) => `${from.lesson}-${from.index}`; // a question pays once a day, so that repeating an easy one brings nothing

// ---- Right at the first try. `firsts` holds how the very first run of each quiz and lab went: 1 when all of it
// was right, and 0 when not. `before` says that it was already done at some time before this was counted.
// `row` is how many of them in a row were all right: now, and at best. A first run with a miss ends the
// row. Trying again neither adds to it nor ends it.
function firstTry(journey, what, perfect, before = false) {
  if ((journey.firsts || {})[what] !== undefined) return journey;
  const good = perfect && !before, row = journey.row || { now: 0, best: 0 }, now = before ? row.now : good ? row.now + 1 : 0;
  return { ...journey, firsts: { ...journey.firsts, [what]: good ? 1 : 0 }, row: { now, best: Math.max(row.best, now) } };
}
const firstsOf = (journey) => Object.values(journey.firsts || {}).filter((n) => n === 1).length;
const rowOf = (journey) => journey.row || { now: 0, best: 0 };
const FIRSTS = [1, 5, 15, 30], ROWS = [3, 5, 10]; // so many bring a badge

// ---- Questions to see again. A wrong answer puts one on the list, a right one takes it off.
const sameAsk = (a, b) => a.lesson === b.lesson && a.index === b.index;
const answered = (missed, from, right) => { const rest = missed.filter((m) => !sameAsk(m, from)); return right ? rest : [...rest, { lesson: from.lesson, index: from.index }].slice(-60); };

// The last `count` days, oldest first.
const lastDays = (days, now, count) => Array.from({ length: count }, (_, i) => { const at = dayBefore(now, count - 1 - i); return { name: dayName(at), date: at, done: !!days[dayName(at)], today: i === count - 1 }; });

// A quiz is passed with at most one mistake, however long it is.
const passed = (best) => !!best && best.right >= best.of - 1;
// How far one lesson is, from 0 to 1: half for hearing its ideas, half for its quiz.
function share(lesson, ideas, journey, progress) {
  const heard = Math.min(1, (journey.heard[lesson] || 0) / ideas), best = progress[lesson];
  return 0.5 * heard + (passed(best) ? 0.5 : best ? 0.5 * Math.min(0.8, best.right / best.of) : 0);
}

const { LAB_BADGES, labBadges } = require('./labs');

const BADGES = [
  { id: 'first', name: 'First step', how: 'Finish your first quiz.' },
  { id: 'perfect', name: 'Full marks', how: 'Get every answer of a quiz right.' },
  { id: 'streak3', name: 'Three in a row', how: 'Learn on 3 days in a row.' },
  { id: 'streak7', name: 'A whole week', how: 'Learn on 7 days in a row.' },
  { id: 'streak30', name: 'A whole month', how: 'Learn on 30 days in a row.' },
  { id: 'level0', name: 'Ready to go', how: 'Finish everything under "Start here".' },
  { id: 'level1', name: 'First models', how: 'Finish layer 1.' },
  { id: 'level2', name: 'Picture reader', how: 'Finish layer 2.' },
  { id: 'level3', name: 'Word wizard', how: 'Finish layer 3.' },
  { id: 'level4', name: 'Puzzle solver', how: 'Finish layer 4.' },
  { id: 'level5', name: 'Creator', how: 'Finish layer 5.' },
  { id: 'level6', name: 'Chatbot expert', how: 'Finish layer 6.' },
  { id: 'level7', name: 'Ready for real projects', how: 'Finish layer 7.' },
  { id: 'maker', name: 'Maker', how: 'Build a working model in the Lab.' },
  { id: 'reader', name: 'Collector', how: 'Bookmark 5 ideas.' },
  { id: 'all', name: 'Professor', how: 'Finish every lesson.' },
  { id: 'stars3', name: 'Three stars', how: 'Get three stars in 5 lessons.' },
  { id: 'strict', name: 'High standards', how: 'Ask for two stars or more in Settings, and earn them in 5 lessons.' },
  { id: 'challenge1', name: 'Diver', how: 'Pass your first deep dive quiz.' },
  { id: 'challenge5', name: 'Deep diver', how: 'Pass the deep dive quiz of 5 lessons.' },
  { id: 'challengeDays', name: 'Deep dive streak', how: 'Take a deep dive quiz on 3 days in a row.' },
  { id: 'challengeAll', name: 'Deep network', how: 'Pass the deep dive quiz of every lesson that has one.' },
  ...LAB_BADGES,
  { id: 'once1', name: 'One shot', how: 'Get a quiz or a lab all right at the very first try.' },
  { id: 'once5', name: 'Quick learner', how: 'Get 5 quizzes or labs all right at the very first try.' },
  { id: 'once15', name: 'Sharp mind', how: 'Get 15 quizzes or labs all right at the very first try.' },
  { id: 'once30', name: 'Natural intelligence', how: 'Get 30 quizzes or labs all right at the very first try.' },
  { id: 'row3', name: 'Falling loss', how: 'Get 3 quizzes or labs in a row all right at the first try.' },
  { id: 'row5', name: 'Low loss', how: 'Get 5 quizzes or labs in a row all right at the first try.' },
  { id: 'row10', name: 'Zero loss', how: 'Get 10 quizzes or labs in a row all right at the first try.' },
];
// Which badges the stored data deserves. `lessons` is [{ key, level, hard }], where `hard` says that the
// lesson has a challenge quiz. `more` holds the challenge quizzes taken ({ best: { lesson: { right, of } },
// days: { day: count } }) and `need`, the stars asked for in Settings.
function deserved(journey, progress, lessons, more = {}) {
  const got = new Set(), best = longest(journey.days), done = (l) => passed(progress[l.key]);
  if (Object.keys(progress).length) got.add('first');
  if (Object.values(progress).some((b) => b.right === b.of)) got.add('perfect');
  for (const n of [3, 7, 30]) if (best >= n) got.add(`streak${n}`);
  for (const level of new Set(lessons.map((l) => l.level))) if (lessons.filter((l) => l.level === level).every(done)) got.add(`level${level}`);
  if (journey.made) got.add('maker');
  if (journey.marks.length >= 5) got.add('reader');
  if (lessons.every(done)) got.add('all');
  const stars = lessons.map((l) => starsOf(progress[l.key])), need = needOf(more.need);
  if (stars.filter((n) => n === 3).length >= 5) got.add('stars3');
  if (need >= 2 && stars.filter((n) => n >= need).length >= 5) got.add('strict');
  const hard = (more.challenges && more.challenges.best) || {}, hardDays = (more.challenges && more.challenges.days) || {};
  const won = lessons.filter((l) => passed(hard[l.key])).length, offered = lessons.filter((l) => l.hard);
  if (won >= 1) got.add('challenge1');
  if (won >= 5) got.add('challenge5');
  if (longest(hardDays) >= 3) got.add('challengeDays');
  if (offered.length > 0 && offered.every((l) => passed(hard[l.key]))) got.add('challengeAll');
  // the labs: `more.labs` is { best, ids, hard }, the best runs, the names of the labs on this learner's way, and the advanced ones among them
  if (more.labs) for (const id of labBadges(more.labs.best, more.labs.ids, more.labs.hard)) got.add(id);
  for (const n of FIRSTS) if (firstsOf(journey) >= n) got.add(`once${n}`);
  for (const n of ROWS) if (rowOf(journey).best >= n) got.add(`row${n}`);
  return BADGES.filter((b) => got.has(b.id)).map((b) => b.id);
}

// A challenge quiz that is over: the best score of the lesson is kept, and the day is noted.
function challenged(challenges, lesson, score, day) {
  const best = (challenges && challenges.best) || {}, days = (challenges && challenges.days) || {}, old = best[lesson];
  const better = !old || score.right / score.of > old.right / old.of;
  return { best: better ? { ...best, [lesson]: { right: score.right, of: score.of } } : best, days: { ...days, [day]: (days[day] || 0) + 1 } };
}

const sameMark = (a, b) => a.lesson === b.lesson && a.idea === b.idea;
const toggleMark = (marks, mark) => (marks.some((m) => sameMark(m, mark)) ? marks.filter((m) => !sameMark(m, mark)) : [mark, ...marks]);

// The next reminders, one a day at `minutes` after midnight. None on a day that already had
// some learning, and they stop after two weeks, so nobody is nagged for ever.
const DAYS_AHEAD = 14;
function reminders(days, now, minutes, called = '') {
  const out = [], row = streak(days, now);
  for (let i = 0; i < DAYS_AHEAD; i++) {
    const at = new Date(now.getFullYear(), now.getMonth(), now.getDate() + i, Math.floor(minutes / 60), minutes % 60);
    if (at <= now || (i === 0 && days[dayName(now)])) continue;
    // The row is only still alive on the first day that has no learning yet.
    const alive = row > 0 && (days[dayName(now)] ? i === 1 : i === 0);
    const text = alive ? { title: `Keep your ${row}-day streak`, body: 'One idea or one quiz is enough for today.' } : TEXTS[i % TEXTS.length];
    out.push({ at, title: called ? `${called}: ${text.title}` : text.title, body: text.body });
  }
  return out;
}
const TEXTS = [
  { title: 'Five minutes with Professor Pico?', body: 'Your next idea is waiting.' },
  { title: 'What will the machine learn today?', body: 'Pick up where you left off.' },
  { title: 'A quick quiz?', body: 'Six questions, mixed afresh.' },
  { title: 'Start a new streak', body: 'One idea today is a fine beginning.' },
];
const clock = (minutes) => `${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;

module.exports = { EMPTY, BADGES, introduced, FIRSTS, ROWS, firstTry, firstsOf, rowOf, challenged, POINTS, RANKS, answered, askKey, award, half, worth, placed, unplaced, placeOf, quizzing, inQuiz, isPaid, bestDay, rank, rows, total, clock, dayBefore, dayName, deserved, lastDays, longest, passed, reminders, sameMark, share, streak, toggleMark };
