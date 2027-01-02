// A model before its training and after it, and its settings: see Begin.js.
import { fireEvent, screen } from '@testing-library/react-native';
import { LEARNER, back, openLesson, pass, press, start, stored, tab } from './app';
import { beginning } from '../core/begin';
import { LESSONS, trains } from '../path';

afterEach(() => { jest.useRealTimers(); });
const fresh = { settings: { sound: false }, untrained: true, begin: true };
const nameOf = (lesson) => new RegExp(`^${lesson.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\.`);
const move = async (label, actionName, times = 1) => { for (let k = 0; k < times; k++) await fireEvent(screen.getByLabelText(label, { exact: true }), 'accessibilityAction', { nativeEvent: { actionName } }); await pass(50); };
// Trains to the end at the highest speed.
const finish = async (go) => { const speed = screen.queryByLabelText(/^Speed: .+ Change it$/); if (speed) await press(speed); await move('Speed', 'increment', 7); if (go) await press(screen.getByText(go)); for (let k = 0; k < 200 && screen.queryByText('Pause'); k++) await pass(1000); await pass(100); };
const overview = async () => { await press(screen.getByLabelText(/: the steps of this lesson$/)); };

test('one neuron: explained, then asked before it knows anything, its start, a real correction, the training, and what that changed', async () => {
  await start({ ...fresh, meet: true });
  await openLesson('One neuron', 'keep');
  await press(screen.getByLabelText(/^See what it will learn\. What it will learn/));
  await press(screen.getByText('Skip the explanation'));
  const b = beginning('line');
  expect(screen.getByRole('header', { name: 'What it will learn' })).toBeTruthy();
  expect(screen.queryByText('Should be')).toBeNull(); // first the question, then the answer
  await press(screen.getByText('Ask the untrained model'));
  expect(screen.getByText('None of 3 is right. That is what the training is for.')).toBeTruthy();
  expect(screen.getByLabelText('A house of 100 square metres. It says: nothing, wrong. Should be: about 200 thousand.')).toBeTruthy();
  await press(screen.getByLabelText('Next: Where it starts'));
  expect(screen.getByText(b.start)).toBeTruthy();
  expect(screen.getAllByText('0').length).toBeGreaterThanOrEqual(2); // the weight and the bias
  await press(screen.getByLabelText('Next: How it changes'));
  expect(screen.getByText('0.00 - 0.1 × (-4.47) = 0.45')).toBeTruthy();
  await press(screen.getByText('Start the training'));
  expect(stored('tries').kept.begun).toEqual({ line: true });
  expect(screen.getByText('Pause')).toBeTruthy();
  await finish();
  expect(screen.getByText('What the training changed')).toBeTruthy();
  expect(screen.getByText('3 of 3 right now. Before the training it was 0.')).toBeTruthy();
  expect(screen.getByLabelText('A house of 100 square metres. Before: nothing, wrong. Now: 202 thousand, right. Should be: about 200 thousand.')).toBeTruthy();
  // from there to the settings, which can be changed and put back
  await press(screen.getByText('Change its settings ›'));
  expect(screen.getByText('What do the settings do?')).toBeTruthy();
  expect(screen.getAllByText('17 thousand').length).toBe(2); // in the card, and in the list of runs: the standard result
  expect(screen.getByText('These are the standard settings.')).toBeTruthy();
  await move('Learning rate', 'increment');
  await move('Houses to learn from', 'decrement');
  expect(screen.getByText('Changed. The standard is 0.1.')).toBeTruthy();
  expect(screen.getByText('Changed. The standard is 30.')).toBeTruthy();
  await press(screen.getByText('Back to the standard settings'));
  expect(screen.queryByText(/^Changed\./)).toBeNull();
  expect(stored('tries').kept['design.line']).toMatchObject({ rate: 0.1, houses: 30 });
  await overview();
  await press(screen.getByLabelText(/^See it untrained again\./)); // the second part can be seen again
  await press(screen.getByText('Back to the training'));
  expect(screen.queryByText('Pause')).toBeNull();
}, 120000);

test('a tree: settings of one\'s own are compared with the standard ones, and the overview says when they are better', async () => {
  await start(fresh);
  await openLesson('Deciding by questions');
  await tab('Watch');
  await press(screen.getByText('Skip to the training'));
  await finish();
  await overview();
  await press(screen.getByLabelText('Improve the model. Change the settings, and try to beat the standard ones.'));
  await press(screen.getByText('Give me a hint'));
  expect(screen.getByText(/^One tree learns the wrong labels too/)).toBeTruthy();
  await move('Trees that vote', 'increment', 2);
  await press(screen.getByText('Start with these'));
  await finish('Start asking');
  await tab('Design');
  expect(screen.getByText('Better! 90.3% against 86.6% with the standard settings, with the same luck. Now see if it also wins with new luck.')).toBeTruthy();
  await overview();
  expect(screen.getByLabelText('Improve the model. You did better than the standard settings: 90.3%.')).toBeTruthy();
  await press(screen.getByTestId('more-design')); // and the reasons are on the other side of the same tab
  expect(screen.queryByText('Give me a hint')).toBeNull();
  // it is still known after the app was closed
  await start({ settings: { sound: false }, again: true });
  await openLesson('Deciding by questions', 'keep');
  expect(screen.getByLabelText('Improve the model. You did better than the standard settings: 90.3%.')).toBeTruthy();
}, 120000);

test('every model can be looked at before its training', async () => {
  await start(fresh);
  for (const lesson of LESSONS.filter((l) => trains(l.key))) {
    const b = beginning(lesson.key);
    await openLesson(nameOf(lesson), 'keep');
    await press(screen.getByTestId('flow-before'));
    await press(screen.getByText(b.button));
    for (const row of b.asked) expect(screen.getAllByText(row.truth).length).toBeGreaterThan(0);
    await press(screen.getByLabelText('Next: Where it starts'));
    expect(screen.getByText(b.start)).toBeTruthy();
    await press(screen.getByLabelText('Next: How it changes'));
    expect(screen.getByText(b.change)).toBeTruthy();
    for (const [, text] of b.sum || []) expect(screen.getAllByText(text).length).toBeGreaterThan(0);
    await back();
  }
}, 240000);

test('the digits and a puzzle: before and after, the way back to the standard, and the comparison', async () => {
  await start(fresh);
  await openLesson('Handwritten digits');
  await tab('Watch');
  await press(screen.getByText('Skip to the training'));
  await finish();
  expect(screen.getByText('What the training changed')).toBeTruthy();
  await press(screen.getByText('Can you do better? Change its settings ›'));
  await move('Learning rate', 'increment');
  expect(screen.getByText('Changed. The standard is 0.1.')).toBeTruthy();
  await press(screen.getByText('Back to the standard settings'));
  expect(stored('tries').kept['design.digits'].rate).toBe(0.1);
  await move('Learning rate', 'increment');
  await press(screen.getByText('Train from scratch'));
  await finish('Train');
  await tab('Design');
  expect(screen.getByText(/^Better! 97\.3% against 95\.3%/)).toBeTruthy();
  await back();
  await openLesson('River crossing');
  await tab('Watch');
  await press(screen.getByText('Skip to the training'));
  await finish();
  expect(screen.getByText('What the training changed')).toBeTruthy();
  await press(screen.getByText('Can you do better? Change its settings ›'));
  await move('Learning rate', 'increment');
  await press(screen.getByText('Back to the standard settings'));
  expect(stored('tries').kept['design.river'].rate).toBe(0.01);
  await move('Learning rate', 'increment');
  await press(screen.getByText('Train again'));
  await finish();
  await tab('Design');
  expect(screen.getByText(/^Better! 4 attempts against 9 attempts/)).toBeTruthy();
}, 240000);

test('the younger classes keep their simple view, without these steps', async () => {
  await start({ ...fresh, learner: { ...LEARNER, grade: '3', level: 'new' } });
  await openLesson('Guess the price', 'keep');
  expect(screen.queryByTestId('flow-before')).toBeNull();
  expect(screen.queryByTestId('flow-tune')).toBeNull();
  await tab('Watch');
  expect(screen.queryByText('What it will learn')).toBeNull();
}, 60000);
