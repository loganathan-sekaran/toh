// The training of a model is a step of its lesson: the quiz and the next lesson wait for it.
import { screen } from '@testing-library/react-native';
import { LABS_DONE, LEARNER, back, cardOf, openLesson, pass, press, start, stored, tab } from './app';
import { LESSONS, trains } from '../path';

afterEach(() => { jest.useRealTimers(); });

const good = { right: 6, of: 6 }, place = LESSONS.findIndex((l) => l.key === 'line'), after = LESSONS[place + 1];
const BEFORE = Object.fromEntries(LESSONS.slice(0, place).map((l) => [l.key, good]));
const strict = (progress = {}, extra = {}) => ({ settings: { sound: false, stars: 1 }, untrained: true, extra: { ...LABS_DONE, 'ai-tutor:progress': { ...BEFORE, ...progress }, ...extra } });
const disabled = (label) => screen.getByLabelText(label).props.accessibilityState.disabled;
const nameOf = (lesson) => new RegExp(`^${lesson.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\.`);

test('one neuron: its steps are all listed, and the quiz opens only when the model was trained to the end', async () => {
  await start(strict());
  await openLesson('One neuron', 'keep');
  const order = screen.getAllByTestId(/^(flow|more)-/).map((e) => e.props.testID);
  expect(order.slice(0, 6)).toEqual(['flow-lesson', 'flow-before', 'flow-train', 'flow-quiz', 'flow-deep', 'flow-tune']);
  expect(order).toEqual(expect.arrayContaining(['more-scores', 'more-design']));
  expect(disabled('Take the quiz. Opens when the model is trained to the end.')).toBe(true);
  await press(screen.getByLabelText('Train the model. Train it to the end. The quiz and the next lesson wait for it.'));
  await pass(400);
  expect(screen.getByText(/^Train it to the end\./)).toBeTruthy();
  // half a training is not enough
  await press(screen.getByText('Train'));
  await pass(20000);
  await press(screen.getByText('Pause'));
  await press(screen.getByRole('tab', { name: 'Quiz, locked' }));
  expect(screen.getByText('Opens when the model is trained to the end.')).toBeTruthy();
  expect(stored('journey').ever.line).toBeUndefined();
  await press(screen.getByText('Go on'));
  for (let k = 0; k < 120 && !stored('journey').ever.line; k++) await pass(1000);
  expect(stored('journey').ever.line).toBe(1);
  await press(screen.getByText('The model is trained: take the quiz ›'));
  await pass(400);
  expect(screen.getByText(/^Question 1 of/)).toBeTruthy();
  // the title brings the steps back
  await press(screen.getByLabelText(/: the steps of this lesson$/));
  expect(screen.getByLabelText('Train the model again. Trained to the end.')).toBeTruthy();
  await press(screen.getByTestId('more-scores'));
  await pass(400);
  expect(screen.getByText('How is it doing?')).toBeTruthy();
}, 60000);

test('a good quiz alone does not open the next lesson: the card says that the training is missing', async () => {
  await start(strict({ line: good }));
  expect((await cardOf('One neuron')).props.accessibilityLabel).toMatch(/needs its model trained/);
  const next = await cardOf(nameOf(after));
  expect(next.props.accessibilityLabel).toMatch(/Locked: train the model in "One neuron/);
  expect(next.props.accessibilityState.disabled).toBe(true);
  // a training from before this rule counts
  await start(strict({ line: good }, { 'ai-tutor:journey': { ever: { line: 1 } } }));
  expect((await cardOf(nameOf(after))).props.accessibilityState.disabled).toBe(false);
});

test('after the quiz, what comes next names the training and leads to it', async () => {
  await start(strict({ line: good }));
  await openLesson('One neuron');
  await tab('Quiz');
  for (let k = 0; k < 40 && !screen.queryByText('Continue ›'); k++) {
    const go = screen.queryByText('Next question') || screen.queryByText('See my score') || screen.queryByText(/^Try (again|the)/);
    if (go) { await press(go); continue; }
    await press(screen.getAllByRole('radio')[0]);
    await press(screen.getByText(/^Check answer/));
  }
  await press(screen.getByText('Continue ›'));
  expect(screen.queryByLabelText(/^Next lesson: /)).toBeNull();
  expect(screen.getByText('Now the training: the next lesson opens when the model of this lesson is trained to the end.')).toBeTruthy();
  await press(screen.getByText('Train the model'));
  await pass(400);
  expect(screen.getByText(/^Train it to the end\./)).toBeTruthy();
});

test('every lesson with a model lists its training, and one without does not', async () => {
  await start({ settings: { sound: false }, untrained: true });
  for (const lesson of LESSONS) {
    await openLesson(nameOf(lesson), 'keep');
    expect([lesson.key, !!screen.queryByTestId('flow-train')]).toEqual([lesson.key, trains(lesson.key)]);
    await back();
  }
}, 120000);

test('the youngest train too: their quiz waits for it', async () => {
  const { wayFor } = require('../path'), way = wayFor({ grade: '3', part: 0 });
  const lesson = way.lessons.find((l) => trains(l.key));
  await start({ ...strict(), learner: { ...LEARNER, grade: '3', level: 'new' }, extra: { 'ai-tutor:progress': Object.fromEntries(way.lessons.slice(0, way.lessons.indexOf(lesson)).map((l) => [way.key(l.key), good])) } });
  await openLesson(nameOf(lesson));
  expect(screen.getByRole('tab', { name: 'Quiz, locked' })).toBeTruthy();
  await tab('Watch');
  expect(screen.getByText(/^Train it to the end\./)).toBeTruthy();
});
