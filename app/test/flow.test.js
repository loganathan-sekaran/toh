const test = require('node:test');
const assert = require('node:assert/strict');
const { flowOf } = require('../core/flow');

const labs = [{ id: 'a:0' }, { id: 'a:1' }, { id: 'a:2', hard: true }], ok = { right: 8, of: 10 }, low = { right: 4, of: 10 };
const states = (flow) => Object.fromEntries(flow.steps.map((step) => [step.key, step.state]));

test('a new lesson: only the lesson itself is open, and it is the step to take', () => {
  const flow = flowOf({ labs, challenge: true });
  assert.deepEqual(states(flow), { lesson: 'now', quiz: 'locked', labs: 'locked', deep: 'locked', hard: 'locked' });
  assert.deepEqual(flow.open, { quiz: false, labs: false, deep: false, hard: false });
  assert.match(flow.steps[1].note, /Opens when the lesson is read to its end/);
  assert.match(flow.steps[2].note, /Opens after the lesson and its quiz/);
});

test('read to its end: the quiz opens and is the step to take, the labs wait for it', () => {
  const flow = flowOf({ read: true, labs, challenge: true });
  assert.deepEqual(states(flow), { lesson: 'done', quiz: 'now', labs: 'locked', deep: 'locked', hard: 'locked' });
  assert.equal(flow.open.quiz, true);
  assert.match(flow.steps[1].note, /It needs one star to go on/);
  assert.match(flow.steps[2].note, /Opens when the quiz has one star/);
  // a quiz without its stars does not open the labs
  const failed = flowOf({ read: true, quiz: { right: 1, of: 6 }, labs, challenge: true });
  assert.equal(states(failed).quiz, 'now');
  assert.equal(failed.open.labs, false);
  assert.match(failed.steps[1].note, /Best: 1 of 6, 0 of 3 stars\. It needs one star\./);
  // and with two stars asked for, one star is not enough
  assert.equal(flowOf({ read: true, quiz: { right: 3, of: 6 }, need: 2, labs }).open.labs, false);
});

test('the quiz done: the labs open and are the step to take, the deeper things wait for them', () => {
  const flow = flowOf({ read: true, quiz: { right: 6, of: 6 }, labs, challenge: true });
  assert.deepEqual(states(flow), { lesson: 'done', quiz: 'done', labs: 'now', deep: 'locked', hard: 'locked' });
  assert.match(flow.steps[2].note, /0 of 2 labs passed/);
  assert.match(flow.steps[3].note, /Opens when the quiz and the labs are done/);
  // one of two regular labs is not all of them
  const half = flowOf({ read: true, quiz: { right: 6, of: 6 }, labs, labBest: { 'a:0': ok, 'a:1': low }, challenge: true });
  assert.equal(states(half).labs, 'now');
  assert.equal(half.open.deep, false);
  assert.equal(half.open.hard, false);
});

test('quiz and labs done: the deep dive quiz and the advanced lab can be taken at any time', () => {
  const flow = flowOf({ read: true, quiz: { right: 6, of: 6 }, labs, labBest: { 'a:0': ok, 'a:1': ok }, challenge: true });
  assert.deepEqual(states(flow), { lesson: 'done', quiz: 'done', labs: 'done', deep: 'open', hard: 'open' });
  assert.deepEqual(flow.open, { quiz: true, labs: true, deep: true, hard: true });
  const all = flowOf({ read: true, quiz: { right: 6, of: 6 }, labs, labBest: { 'a:0': ok, 'a:1': ok, 'a:2': ok }, challenge: true, challengeBest: { right: 4, of: 5 } });
  assert.deepEqual(states(all), { lesson: 'done', quiz: 'done', labs: 'done', deep: 'done', hard: 'done' });
  assert.match(all.steps[3].note, /Best: 4 of 5/);
});

test('a lesson without labs goes from the quiz to the deep dive, and one without a deep dive has no such step', () => {
  let flow = flowOf({ read: true, quiz: { right: 6, of: 6 }, challenge: true });
  assert.deepEqual(states(flow), { lesson: 'done', quiz: 'done', deep: 'open' });
  flow = flowOf({ read: true, challenge: true });
  assert.match(flow.steps[2].note, /Opens when the quiz is done/);
  assert.deepEqual(Object.keys(states(flowOf({ read: true }))), ['lesson', 'quiz']);
});

test('where every lesson is open, nothing in a lesson is locked but the advanced lab before the regular ones', () => {
  const flow = flowOf({ need: 0, labs, challenge: true });
  assert.deepEqual(flow.open, { quiz: true, labs: true, deep: true, hard: false });
  assert.equal(states(flow).hard, 'locked');
  assert.equal(states(flow).lesson, 'now');
  assert.equal(states(flow).quiz, 'open'); // one step to take now, not two
  assert.match(flow.steps[1].note, /Not taken yet/);
  assert.equal(flowOf({ need: 0, labs, labBest: { 'a:0': ok, 'a:1': ok } }).open.hard, true);
});

test('in testing mode everything is open at once, also the advanced lab and the deep dive', () => {
  const flow = flowOf({ free: true, need: 0, labs, challenge: true });
  assert.deepEqual(flow.open, { quiz: true, labs: true, deep: true, hard: true });
  assert.equal(flow.steps.some((step) => step.state === 'locked'), false);
  // a lesson without labs or a deep dive gets none from it
  assert.deepEqual(flowOf({ free: true, need: 0 }).open, { quiz: true, labs: false, deep: false, hard: false });
});

test('a lesson with a model: the training comes between the lesson and its quiz, and the quiz waits for it', () => {
  const given = { trains: true, challenge: true };
  let flow = flowOf(given);
  assert.deepEqual(states(flow), { lesson: 'now', train: 'open', quiz: 'locked', deep: 'locked' });
  assert.deepEqual(flow.steps.map((step) => step.key), ['lesson', 'train', 'quiz', 'deep']);
  assert.match(flow.steps[2].note, /Opens when the lesson is read and the model is trained/);
  flow = flowOf({ ...given, read: true });
  assert.deepEqual(states(flow), { lesson: 'done', train: 'now', quiz: 'locked', deep: 'locked' });
  assert.match(flow.steps[1].note, /The quiz and the next lesson wait for it/);
  assert.match(flow.steps[2].note, /Opens when the model is trained to the end/);
  flow = flowOf({ ...given, read: true, trained: true });
  assert.deepEqual(states(flow), { lesson: 'done', train: 'done', quiz: 'now', deep: 'locked' });
  flow = flowOf({ ...given, read: true, trained: true, quiz: { right: 6, of: 6 } });
  assert.deepEqual(states(flow), { lesson: 'done', train: 'done', quiz: 'done', deep: 'open' });
  // trained before it was read: the quiz waits for the lesson
  assert.match(flowOf({ ...given, trained: true }).steps[2].note, /Opens when the lesson is read to its end/);
});

test('a quiz that was taken before the training was asked for stays open, and the training is the step to take', () => {
  const flow = flowOf({ trains: true, challenge: true, read: true, quiz: { right: 6, of: 6 } });
  assert.deepEqual(states(flow), { lesson: 'done', train: 'now', quiz: 'done', deep: 'locked' });
  assert.match(flow.steps[1].note, /The next lesson waits for it/);
  assert.match(flow.steps[3].note, /Opens when the model is trained/);
});

test('where nothing is asked for, the training is listed and holds nothing up', () => {
  for (const flow of [flowOf({ trains: true, need: 0 }), flowOf({ trains: true, need: 0, free: true })]) {
    assert.equal(flow.open.quiz, true);
    assert.equal(flow.steps[1].note, 'Not trained to the end yet.');
  }
});
