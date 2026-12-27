// Stars for a lesson, from the best score of its quiz, and what they open.
//   one star    more than a third of the answers right
//   two stars   more than two thirds right
//   three stars every answer right
// With six questions that is 3, 5 and 6 right answers.

const starsOf = (best) => (!best || !best.of ? 0 : best.right >= best.of ? 3 : 3 * best.right > 2 * best.of ? 2 : 3 * best.right > best.of ? 1 : 0);

// How many stars a lesson needs before the next one opens, as chosen in Settings: 1 unless something
// else is chosen, 2 or 3 for those who want it stricter, and 0 for those who want every lesson open.
const needOf = (setting) => (setting === 0 || setting === 2 || setting === 3 ? setting : 1);
// Whether a lesson has what the next one asks for. Its quiz must have been taken in any case.
const enough = (best, need) => !!best && starsOf(best) >= needOf(need);

// Which lessons of a way are still locked. `lessons` are in the order of the way, each with the key of
// its score; `start` is where the way begins for this learner, and what lies before it is free.
// The first lesson without enough stars is the one to work on. Everything after it is locked, except
// what was taken before: a lesson with a score stays open whatever the rule becomes later.
function lockedOf(lessons, progress, need, start = 0) {
  const gate = lessons.findIndex((l, i) => i >= start && !enough(progress[l.key], need));
  const locked = new Set();
  if (gate >= 0 && needOf(need) > 0) lessons.forEach((l, i) => { if (i > gate && !progress[l.key]) locked.add(l.key); });
  return { locked, gate: gate >= 0 ? lessons[gate] : null };
}

// In words, for a card and for a screen reader: "2 of 3 stars".
const starsText = (n) => `${n} of 3 stars`;

module.exports = { enough, lockedOf, needOf, starsOf, starsText };
