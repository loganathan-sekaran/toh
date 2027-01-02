// The order of things inside one lesson. It is one way, not a choice:
//   the lesson, read to its end, then a look at its model before the training and the training itself where it has one,
//   then its quiz, then its labs,
// and after all of these what goes deeper: the deep dive quiz, the advanced labs, and doing better than the standard settings. A part that a lesson does not
// have is left out. Where every lesson is open (Settings asks for no stars), nothing in a lesson is locked either,
// except the advanced labs before the regular ones.
const { enough, needOf, starsOf } = require('./stars');
const { labPassed } = require('./labs');

const WANTS = ['', 'one star', 'two stars', 'three stars'];

// `read`       the lesson was read to its end
// `trains`     it has a model to train, and `trained` that this was done to its end once
// `prepares`   the model is looked at before its training (see Begin.js), and `prepared` that this was done. Nothing waits for it
// `tune`       how far the learner got with settings of their own: { done, note } (see core/tune.js), or nothing
// `quiz`       its best quiz ({ right, of }) or nothing, `need` the stars asked for in Settings
// `labs`       its labs ([{ id, hard }]), `labBest` the best runs of all labs
// `challenge`  whether it has a deep dive quiz, `challengeBest` its best run
// Gives what is open (`open.quiz`, `.labs`, `.deep`, `.hard`), what is done, and the steps in their
// order: { key, state, note }, where `state` is 'done', 'now' (the one step to take next), 'open' or
// 'locked', and `note` says how the step stands or what opens it.
// `free`       everything is open, whatever was done: the testing mode
function flowOf({ read = false, trains = false, trained = false, prepares = false, prepared = false, tune = null, quiz = null, need = 1, labs = [], labBest = {}, challenge = false, challengeBest = null, free = false }) {
  const strict = needOf(need) > 0, wants = WANTS[needOf(need)];
  const regular = labs.filter((lab) => !lab.hard), hard = labs.filter((lab) => lab.hard);
  const quizDone = strict ? enough(quiz, need) : !!quiz, labsDone = regular.every((lab) => labPassed(labBest[lab.id])), labsPassed = regular.filter((lab) => labPassed(labBest[lab.id])).length;
  // the quiz waits for the training, but one that was taken before the training was asked for stays open
  const modelDone = !trains || trained;
  const open = {
    quiz: !strict || (read && (modelDone || !!quiz)),
    labs: regular.length > 0 && (!strict || (read && quizDone)),
    deep: challenge && (!strict || (read && modelDone && quizDone && labsDone)),
    hard: hard.length > 0 && labsDone && (!strict || (read && quizDone)),
  };
  if (free) Object.assign(open, { quiz: true, labs: regular.length > 0, deep: challenge, hard: hard.length > 0 });
  const steps = [{ key: 'lesson', state: read ? 'done' : 'now', note: read ? 'Read to its end.' : trains ? 'Read it to its end, then train the model.' : 'Read it to its end: then the quiz opens.' }];
  if (trains && prepares) steps.push({ key: 'before', state: prepared || trained ? 'done' : 'now', note: prepared || trained ? 'You have seen it untrained. Look again at any time.' : 'What it will learn, where its numbers begin, and what it gets wrong so far.' });
  if (trains) steps.push({ key: 'train', state: trained ? 'done' : 'now',
    note: trained ? 'Trained to the end.' : !strict ? 'Not trained to the end yet.' : open.quiz ? 'Train it to the end. The next lesson waits for it.' : 'Train it to the end. The quiz and the next lesson wait for it.' });
  steps.push({ key: 'quiz', state: !open.quiz ? 'locked' : quizDone ? 'done' : 'now',
    note: !open.quiz ? (modelDone ? 'Opens when the lesson is read to its end.' : read ? 'Opens when the model is trained to the end.' : 'Opens when the lesson is read and the model is trained.') : quiz ? `Best: ${quiz.right} of ${quiz.of}, ${starsOf(quiz)} of 3 stars.${quizDone ? '' : ` It needs ${wants}.`}` : strict ? `It needs ${wants} to go on.` : 'Not taken yet.' });
  if (regular.length) steps.push({ key: 'labs', state: !open.labs ? 'locked' : labsDone ? 'done' : 'now',
    note: !open.labs ? (read ? `Opens when the quiz has ${wants}.` : 'Opens after the lesson and its quiz.') : `${labsPassed} of ${regular.length} labs passed.` });
  if (challenge) steps.push({ key: 'deep', state: !open.deep ? 'locked' : challengeBest ? 'done' : 'open',
    note: !open.deep ? (quizDone && !modelDone ? 'Opens when the model is trained to the end.' : regular.length ? 'Opens when the quiz and the labs are done.' : 'Opens when the quiz is done.') : challengeBest ? `Best: ${challengeBest.right} of ${challengeBest.of}. Harder questions, double points.` : 'Harder questions, double points.' });
  if (hard.length) steps.push({ key: 'hard', state: !open.hard ? 'locked' : hard.every((lab) => labPassed(labBest[lab.id])) ? 'done' : 'open',
    note: !open.hard ? 'Opens when the quiz and the labs are done.' : 'Harder cases, double points.' });
  if (trains && tune) steps.push({ key: 'tune', state: tune.done ? 'done' : 'open', note: tune.note });
  // only the first step that is still to do is the one to take now
  let taken = false;
  for (const step of steps) if (step.state === 'now') { if (taken) step.state = 'open'; taken = true; }
  return { open, strict, read, trained: modelDone, quizDone, labsDone, steps };
}

module.exports = { flowOf };
