// The models that a learner has trained, kept with everything that is needed to compare them and to get them back: the settings, the
// luck and how long they trained, and what came out in the test. The weights are not kept: from the same settings and the same luck
// the same model comes out, so it is trained again when it is opened.
//   all  { lesson: [{ n, at, settings, seed, steps, accuracy, error, tested, own, shape }] }   `n` is its number, which never changes
const { compare } = require('./exam');
const { fixedIn, same } = require('./tune');

const MOST = 30; // for each lesson
const recipe = (m) => JSON.stringify([Object.entries(m.settings).sort(), m.seed, m.steps]);
// Only models for the same task can be compared.
const taskOf = (lesson, settings) => JSON.stringify(fixedIn(lesson).map((key) => settings[key]));
const resultOf = (m) => ({ accuracy: m.accuracy, error: m.error, n: m.tested, own: m.own });

// The models in the order of their training, each with how it did against the best one before it:
//   'first', 'better', 'same' or 'worse'      `best` marks the best of all
function judged(lesson, list, standard) {
  const bests = {}, out = list.map((m) => {
    const task = taskOf(lesson, m.settings), best = bests[task], how = best ? compare(lesson, resultOf(m), resultOf(best)) : null, verdict = how === null ? 'first' : how > 0 ? 'better' : how < 0 ? 'worse' : 'same';
    if (!best || how > 0) bests[task] = m;
    return { ...m, task, verdict, before: best ? best.n : null, standard: same(m.settings, standard) };
  });
  return out.map((m) => ({ ...m, best: bests[m.task].n === m.n }));
}
// What is shown for the task of these `settings`: its models, the best one, and how many there are for other tasks.
function viewOf(all, lesson, settings, standard) {
  const list = judged(lesson, (all || {})[lesson] || [], standard), models = list.filter((m) => m.task === taskOf(lesson, settings));
  return { models, best: models.find((m) => m.best) || null, others: list.filter((m) => m.task !== taskOf(lesson, settings)) };
}
// The best one first, then by how well they did, and the newer one first among equals.
const ranked = (lesson, models) => models.slice().sort((a, b) => (b.best - a.best) || compare(lesson, resultOf(b), resultOf(a)) || b.n - a.n);

// Keeps a model. One that was trained in exactly the same way is the same model, and is not kept twice.
function keep(all, lesson, run, standard) {
  const list = (all || {})[lesson] || [], had = list.find((m) => recipe(m) === recipe(run));
  if (had) return all;
  let next = [...list, { ...run, n: list.reduce((n, m) => Math.max(n, m.n), 0) + 1 }];
  if (next.length > MOST) { const marks = judged(lesson, next, standard), gone = marks.find((m) => !m.best && !m.standard); next = next.filter((m) => m.n !== (gone ? gone.n : next[0].n)); }
  return { ...all, [lesson]: next };
}
const drop = (all, lesson, n) => ({ ...all, [lesson]: ((all || {})[lesson] || []).filter((m) => m.n !== n) });
const find = (all, lesson, run) => ((all || {})[lesson] || []).find((m) => recipe(m) === recipe(run)) || null;

module.exports = { MOST, drop, find, judged, keep, ranked, resultOf, taskOf, viewOf };
