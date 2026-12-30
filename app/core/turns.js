// "Your turn": making a model of your own in the Lab. Each kind belongs to a level, and opens when
// that level is finished: every lesson in it is either learned, with all its ideas heard, or its
// quiz is passed. A starting test that puts the learner behind the level counts as passed too.
const { passed } = require('./journey');

const TURNS = [
  { kind: 'pictures', level: 2, name: 'Make your own picture model', about: 'Draw small pictures and teach a network to tell them apart, in seven steps.' },
  { kind: 'sentences', level: 3, name: 'Make your own sentence model', about: 'Type sentences and teach a model to sort new ones, in seven steps.' },
  { kind: 'maze', level: 4, name: 'Make your own maze', about: 'Build a maze and let a learner find its way, in seven steps.' },
];
// Lessons that a model of one's own does not wait for: they tell of models, and nothing in them is trained.
const ASIDE = ['faces', 'finding', 'transfer', 'speech', 'translate', 'robots'];
// `lessons` is [{ key, level, ideas }] in the order of the way, `start` where the test put the
// learner, and `made` the kinds of model they already have, which stay open.
const finished = (level, lessons, start, heard, progress) => {
  const own = lessons.map((l, i) => ({ ...l, i })).filter((l) => l.level === level && !ASIDE.includes(l.key.split('@')[0]));
  return own.length > 0 && own.every((l) => l.i < start || passed(progress[l.key]) || (heard[l.key] || 0) >= l.ideas);
};
const openTurns = ({ lessons, start }, heard, progress, made = []) => TURNS.filter((t) => made.includes(t.kind) || finished(t.level, lessons, start, heard, progress));

module.exports = { TURNS, finished, openTurns };
