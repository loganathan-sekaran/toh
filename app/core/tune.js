// After its training, a learner changes the settings of a model and tries to do better than with the standard ones.
//   fixed  settings that change the task or its data. Two runs can only be compared when these are the same
//   tried  how many mixes of the others were tried by scripts/measure-room.js, where none was clearly better
//   room   there is room: `hint` says where, and `better` is a change that wins with the first luck (test/tune.test.js checks it)
const { BY_KEY } = require('../lessons');
const TUNE = {
  line: { fixed: ['houses', 'luck'], tried: 18 },
  boundary: { fixed: ['pattern'], room: true, hint: 'Give it many more hidden units, and a smaller learning rate to go with them.', better: { units: 16, rate: 0.01 } },
  flowers: { tried: 54 },
  tree: { fixed: ['pattern', 'mistakes'], room: true, hint: 'One tree learns the wrong labels too. Many trees that vote are harder to fool.', better: { trees: 25 } },
  clusters: { fixed: ['k', 'groups', 'spread'], room: true, hint: 'Two centres can begin in the same group and stay there. Choose another way to start.', better: { start: 'spread' } },
  digits: { room: true, hint: 'The learning rate is careful. See what happens one step higher.', better: { rate: 0.3 } },
  squeeze: { fixed: ['digits'], room: true, hint: 'Two numbers cannot hold much of a picture. Let more of them through.', better: { code: 16 } },
  letters: { fixed: ['words'], tried: 60 },
  meanings: { tried: 256 },
  mood: { fixed: ['tricky'], room: true, hint: 'It does not understand "not good", because it looks at single words. Let it look at more.', better: { model: 'pairs' } },
  attention: { fixed: ['task', 'length'], tried: 40 },
  maze: { fixed: ['maze', 'slip'], tried: 150 },
  river: { room: true, hint: 'The learning rate is careful. See what happens one step higher.', better: { rate: 0.03 } },
  hanoi: { room: true, hint: 'More practice after each failure gives it more to study, and a higher learning rate uses it faster.', better: { rate: 0.03, practiceMoves: 480 } },
  chess: { room: true, hint: 'It plays many moves at random and learns slowly. Try less curiosity and a higher learning rate.', better: { curiosity: 0.1, rate: 0.01 } },
  gan: { fixed: ['shape'], room: true, hint: 'The forger only learns from what the detective says. A detective that studies more gives better advice.', better: { balance: 3 } },
  diffusion: { fixed: ['shape'], tried: 20 },
  tokens: { fixed: ['text'], tried: 4 },
  nextword: { tried: 48 },
  rag: { fixed: ['library'], room: true, hint: 'Look at the questions that no note can answer. What should it say then?', better: { honest: 'yes' } },
  agent: { room: true, hint: 'Look at the goals with three things to buy. It forgets the first price again.', better: { memory: 3 } },
};
// The measure that counts. The digits and the two puzzles have screens of their own, and theirs stand here.
const MOST = 300, puzzle = { name: 'Attempts until it has learned it', better: 'low', format: (v) => (v >= MOST ? 'not learned' : `${v} attempts`) };
const OWN = { digits: { name: 'Accuracy on unseen pictures', better: 'high', format: (v) => `${Math.floor(v * 1000) / 10}%` }, river: puzzle, hanoi: puzzle };
const mainOf = (lesson) => OWN[lesson] || BY_KEY[lesson].measures.find((m) => m.main);
const fixedIn = (lesson) => TUNE[lesson].fixed || [];

// Whether one result is better than another, as far as can be seen: what reads the same counts as the same.
// `main` is the measure that counts: { better: 'low' or 'high', format }.
const better = (main, a, b) => (main.better === 'low' ? a < b : a > b) && main.format(a) !== main.format(b);
const same = (a, b) => Object.keys(b).every((key) => a[key] === b[key]);

// A training that came to its end. `all` is what is kept: for each lesson { standard: { luck: score }, best, last }.
// `run` is { settings, seed, score }, and `standard` are the settings that the lesson begins with.
// The same luck gives the same start and the same data, so only runs with the same luck are compared.
function noted(all, lesson, main, standard, { settings, seed, score }) {
  const old = all[lesson] || {}, known = old.standard || {};
  if (same(settings, standard)) return { ...all, [lesson]: { ...old, standard: { ...known, [seed]: score }, last: null } };
  const off = fixedIn(lesson).filter((key) => settings[key] !== standard[key]), against = known[seed];
  const how = off.length ? 'other' : against === undefined ? 'alone' : better(main, score, against) ? 'won' : better(main, against, score) ? 'lost' : 'even';
  const run = { settings, seed, score, against, how, off }, best = how === 'won' && (!old.best || better(main, score, old.best.score)) ? run : old.best;
  return { ...all, [lesson]: { ...old, standard: known, last: run, ...(best ? { best } : {}) } };
}

const list = (names) => names.map((n) => `"${n.replace(/"/g, '')}"`).join(' and ');
// What is said about the last run, and how it stands altogether. `names` are the names of the settings by their keys.
function told(lesson, main, entry = {}, names = {}) {
  const { last, best, standard = {} } = entry, known = standard[last ? last.seed : Object.keys(standard).pop()], to = TUNE[lesson];
  const task = to.room ? 'The standard settings leave room. Change one thing at a time, train again, and see if it gets better.' : `The standard settings are hard to beat here: we tried ${to.tried} mixes, and none was clearly better. Change them all the same, and see what gets worse.`;
  const keep = fixedIn(lesson).length ? `Leave ${list(fixedIn(lesson).map((k) => names[k] || k))} ${fixedIn(lesson).length > 1 ? 'as they are, because they change' : 'as it is, because it changes'} the task itself.` : null;
  const said = !last ? null
    : last.how === 'won' ? `Better! ${main.format(last.score)} against ${main.format(last.against)} with the standard settings, with the same luck. Now see if it also wins with new luck.`
      : last.how === 'lost' ? `Not better: ${main.format(last.score)} against ${main.format(last.against)} with the standard settings. That tells you something too. Try the other way.`
        : last.how === 'even' ? `The same result as with the standard settings: ${main.format(last.score)}.`
          : last.how === 'other' ? `This run got ${main.format(last.score)}, but on another task: ${list(last.off.map((k) => names[k] || k))} changed. So it cannot be compared.`
            : `This run got ${main.format(last.score)}. Train the standard settings once with the same luck, to have something to compare with.`;
  return { task, keep, said, good: !!last && last.how === 'won', standard: known === undefined ? null : main.format(known), best: best ? main.format(best.score) : null };
}

// How the step "improve the model" stands on the overview: { done, note }.
function stepOf(lesson, main, entry = {}, trained = false) {
  if (!trained) return { done: false, note: 'After its training: change the settings, and see what they do.' };
  if (entry.best) return { done: true, note: `You did better than the standard settings: ${main.format(entry.best.score)}.` };
  if (!TUNE[lesson].room) return entry.last ? { done: true, note: 'You tried settings of your own.' } : { done: false, note: 'Change the settings, and see what gets worse.' };
  return { done: false, note: entry.last ? 'Not better yet. Try other settings.' : 'Change the settings, and try to beat the standard ones.' };
}

module.exports = { MOST, TUNE, better, fixedIn, mainOf, noted, same, stepOf, told };
