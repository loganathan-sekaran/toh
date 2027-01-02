// After its training, a learner changes the settings of a model and tries to do better than with the standard ones.
//   fixed  settings that change the task or its data. Two runs can only be compared when these are the same
//   room   there is room: `hint` says where, and `better` is a change that wins with the first luck (test/tune.test.js checks it)
const { BY_KEY } = require('../lessons');
const TUNE = {
  line: { fixed: ['luck'] },
  boundary: { fixed: ['pattern'], room: true, hint: 'Give it many more hidden units, and a smaller learning rate to go with them.', better: { units: 16, rate: 0.01 } },
  flowers: { room: true, hint: 'It sees only the petals. Show it everything that was measured, and give it hidden units to make use of it.', better: { inputs: 'all', model: 'dense' } },
  tree: { fixed: ['pattern'], room: true, hint: 'One tree learns the wrong labels too. Many trees that vote are harder to fool.', better: { trees: 25 } },
  clusters: { fixed: ['groups', 'spread'], room: true, hint: 'Two centres can begin in the same group and stay there. Choose another way to start.', better: { start: 'spread' } },
  digits: { room: true, hint: 'The learning rate is careful. See what happens one step higher.', better: { rate: 0.3 } },
  squeeze: { fixed: ['digits'], room: true, hint: 'Two numbers cannot hold much of a picture. Let more of them through.', better: { code: 16 } },
  letters: { fixed: ['words'] },
  meanings: { },
  mood: { room: true, hint: 'It does not understand "not good", because it looks at single words. Let it look at more.', better: { model: 'pairs' } },
  attention: { fixed: ['task', 'length'] },
  maze: { fixed: ['maze', 'slip'] },
  river: { room: true, hint: 'The learning rate is careful. See what happens one step higher.', better: { rate: 0.03 } },
  hanoi: { room: true, hint: 'More practice after each failure gives it more to study, and a higher learning rate uses it faster.', better: { rate: 0.03, practiceMoves: 480 } },
  chess: {},
  gan: { fixed: ['shape'], room: true, hint: 'The forger only learns from what the detective says. A detective that studies more gives better advice.', better: { balance: 3 } },
  diffusion: { fixed: ['shape'] },
  tokens: { fixed: ['text'] },
  nextword: { },
  rag: { room: true, hint: 'Look at the questions that no note can answer. What should it say then?', better: { honest: 'yes' } },
  agent: { room: true, hint: 'Look at the goals with three things to buy. It forgets the first price again.', better: { memory: 3 } },
};
// The measure that counts in a lesson on the shared training screen.
const mainOf = (lesson) => BY_KEY[lesson].measures.find((m) => m.main);
const fixedIn = (lesson) => TUNE[lesson].fixed || [];

const same = (a, b) => Object.keys(b).every((key) => a[key] === b[key]);

const list = (names) => names.map((n) => `"${n.replace(/"/g, '')}"`).join(' and ');
// What there is to do. `names` are the names of the settings by their keys.
function told(lesson, names = {}) {
  const to = TUNE[lesson];
  return {
    task: to.room ? 'The standard settings leave room. Change one thing at a time, train again, and see if the test gets better.' : 'The standard settings already do well here, and few changes make a real difference. Change them all the same, and see what gets worse.',
    keep: fixedIn(lesson).length ? `If you change ${list(fixedIn(lesson).map((k) => names[k] || k))}, the task itself is another one. Such models are compared among themselves.` : null,
  };
}

// How the step "improve the model" stands on the overview: { done, note }. `view` are the kept models (core/kept.js).
function stepOf(lesson, view, trained = false) {
  if (!trained) return { done: false, note: 'After its training: change the settings, and see what they do.' };
  const own = view.models.filter((m) => !m.standard).length, many = `${view.models.length} ${view.models.length === 1 ? 'model' : 'models'} kept`;
  if (view.best && !view.best.standard && view.models.some((m) => m.standard)) return { done: true, note: `Your settings beat the standard ones. ${many}.` };
  if (!TUNE[lesson].room) return own ? { done: true, note: `You tried settings of your own. ${many}.` } : { done: false, note: 'Change the settings, and see what gets worse.' };
  return { done: false, note: own ? `Not better yet. ${many}. Try other settings.` : 'Change the settings, and try to beat the standard ones.' };
}

module.exports = { TUNE, fixedIn, mainOf, same, stepOf, told };
