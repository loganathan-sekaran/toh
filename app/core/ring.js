// The ring around a lesson on the home screen. It has a part for each thing there is to do in the
// lesson, in their order: the lesson itself, the training of its model where it has one, its quiz, and its labs where it has some. Each part fills
// as it is done, so that one look tells where a lesson stands.
const { enough, needOf } = require('./stars');
const { labPassed } = require('./labs');

// `heard` of `ideas` ideas were heard, `read` says that the lesson was read to its end.
// `trains` says that it has a model, `trained` that it was trained to the end.
// `quiz` is its best quiz or nothing, `need` the stars asked for, `quizzing` that a quiz is under way.
// `labs` are its labs ([{ id, hard }]) and `labBest` the best runs. The advanced labs are extra: they
// do not belong to the ring.
// Gives the parts: { key, share, state }, `share` from 0 to 1 and `state` 'none', 'going' or 'done'.
function ringOf({ heard = 0, ideas = 0, read = false, trains = false, trained = false, quiz = null, need = 1, quizzing = false, labs = [], labBest = {} }) {
  const part = (key, share, going) => ({ key, share: Math.max(0, Math.min(1, share)), state: share >= 1 ? 'done' : share > 0 || going ? 'going' : 'none' });
  const lesson = read ? 1 : ideas > 0 ? Math.min(0.95, heard / ideas) : 0;
  const quizDone = needOf(need) > 0 ? enough(quiz, need) : !!quiz;
  // a quiz that was taken without its stars is half way, and so is one that is under way
  const parts = [part('lesson', lesson, false), ...(trains ? [part('train', trained ? 1 : 0, false)] : []), part('quiz', quizDone ? 1 : quiz ? Math.max(0.5, Math.min(0.9, quiz.right / quiz.of)) : quizzing ? 0.3 : 0, quizzing)];
  const regular = labs.filter((lab) => !lab.hard);
  if (regular.length) {
    const passed = regular.filter((lab) => labPassed(labBest[lab.id])).length, tried = regular.filter((lab) => labBest[lab.id]).length;
    parts.push(part('labs', passed === regular.length ? 1 : Math.max(passed / regular.length, tried > passed ? (passed + 0.5) / regular.length : 0), tried > 0));
  }
  return parts;
}
// Whether everything in the ring is done.
const complete = (parts) => parts.length > 0 && parts.every((p) => p.state === 'done');

// The marks of the ring, clockwise from the top: `each` marks for every part, with a gap between two
// parts. A mark is { part, angle (degrees), lit }. A part that is under way has at least one mark lit,
// and one that is not done never has all of them.
function marksOf(parts, each = 8, gap = 14) {
  const span = 360 / parts.length, out = [];
  parts.forEach((p, k) => {
    const lit = p.state === 'done' ? each : p.state === 'going' ? Math.max(1, Math.min(each - 1, Math.round(p.share * each))) : 0;
    for (let i = 0; i < each; i++) out.push({ part: p.key, angle: k * span + gap / 2 + ((span - gap) * (i + 0.5)) / each, lit: i < lit });
  });
  return out;
}
// In words, for a screen reader.
const WORDS = { lesson: ['lesson not begun', 'lesson being read', 'lesson read'], train: ['model not trained', 'model in training', 'model trained'], quiz: ['quiz not taken', 'quiz under way', 'quiz done'], labs: ['labs not begun', 'labs under way', 'labs done'] };
const ringText = (parts) => parts.map((p) => WORDS[p.key][p.state === 'done' ? 2 : p.state === 'going' ? 1 : 0]).join(', ');

module.exports = { complete, marksOf, ringOf, ringText };
