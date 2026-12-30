const { testingOn } = require('./edition');

// Stars for a lesson, from the best score of its quiz, and what they open.
//   one star    more than a third of the answers right
//   two stars   more than two thirds right
//   three stars every answer right
// With six questions that is 3, 5 and 6 right answers.

const starsOf = (best) => (!best || !best.of ? 0 : best.right >= best.of ? 3 : 3 * best.right > 2 * best.of ? 2 : 3 * best.right > best.of ? 1 : 0);

// How many stars a lesson needs before the next one opens, as chosen in Settings: 1 unless something
// else is chosen, 2 or 3 for those who want it stricter, and 0 for those who want every lesson open.
const needOf = (setting) => (setting === 0 || setting === 2 || setting === 3 ? setting : 1);
// The stars that are asked for just now: none while the testing mode is on, which opens everything.
const askedOf = (settings) => (testingOn(settings) ? 0 : needOf(settings ? settings.stars : 1));
// Whether a lesson has what the next one asks for. Its quiz must have been taken in any case.
const enough = (best, need) => !!best && starsOf(best) >= needOf(need);

// Which lessons of a way are still locked. `lessons` are in the order of the way, each with the key of
// its score; `start` is where the way begins for this learner, and what lies before it is free.
// The first lesson without enough stars is the one to work on. Everything after it is locked, except
// what was taken before: a lesson with a score stays open whatever the rule becomes later.
function lockedOf(lessons, progress, need, start = 0) {
  // `ready: false` on a lesson says that something else is still owed there: its labs (see core/labs.js)
  // A lesson without any score behind one that has a score was added by an update of the app. It waits there to
  // be taken, and holds up nobody who has come further already.
  const far = lessons.reduce((last, l, i) => (progress[l.key] ? i : last), -1);
  const gate = lessons.findIndex((l, i) => i >= start && (i > far || progress[l.key]) && (!enough(progress[l.key], need) || l.ready === false));
  const locked = new Set();
  if (gate >= 0 && needOf(need) > 0) lessons.forEach((l, i) => { if (i > gate && !progress[l.key]) locked.add(l.key); });
  return { locked, gate: gate >= 0 ? lessons[gate] : null };
}

// In words, for a card and for a screen reader: "2 of 3 stars".
const starsText = (n) => `${n} of 3 stars`;

// How the stars of a finished quiz are drawn. Three stars shine strongly and their light moves, two
// shine less, and one star is dull and has no light at all. `glow` is how strong the light behind a
// star is, `wide` how far it reaches as a share of the star, `dull` how pale the star itself is,
// and `moves` whether the light breathes.
const SHINE = [
  { glow: 0, wide: 0, dull: 1, moves: false },
  { glow: 0, wide: 0, dull: 0.7, moves: false },
  { glow: 0.5, wide: 1.7, dull: 1, moves: false },
  { glow: 1, wide: 2.3, dull: 1, moves: true },
];
const shineOf = (n) => SHINE[n >= 0 && n <= 3 ? Math.floor(n) : 0];

// What a learner is asked after a quiz with few stars. One star is not much: he is asked to take the
// lesson again or to try the quiz once more. Two stars get a lighter word, three need none.
const adviceOf = (n, easy) => (n === 1 ? (easy ? 'One star. Hear the story again, or play once more, and you can get more stars.' : 'One star. Take the lesson again, or try the quiz once more, to get more stars.')
  : n === 2 ? (easy ? 'Two stars. Play once more for the third star.' : 'Two stars. One more try can bring the third star.') : null);

module.exports = { askedOf, adviceOf, enough, lockedOf, needOf, shineOf, starsOf, starsText };
