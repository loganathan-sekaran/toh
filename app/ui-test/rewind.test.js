// The controls of a training: to the beginning, back, on, and to any step. See PlayerBar.js and core/rewind.js.
import { fireEvent, screen } from '@testing-library/react-native';
import { LEARNER, openLesson, pass, press, start, stored, tab } from './app';

afterEach(() => { jest.useRealTimers(); });
const open = async (name, more = {}) => { await start({ settings: { sound: false }, ...more }); await openLesson(name); await tab('Watch'); };
const key = (name) => screen.getByLabelText(name, { exact: true }), line = () => screen.queryByLabelText('Go to a step', { exact: true }), told = () => screen.queryByText(/^[A-Z]\w+ \d+ of \d+/);
const move = async (label, actionName, times = 1) => { for (let k = 0; k < times; k++) await fireEvent(key(label), 'accessibilityAction', { nativeEvent: { actionName } }); await pass(50); };
const model = () => screen.getByLabelText(/^The model at work\./).props.accessibilityLabel;
const fast = async () => { await press(screen.getByLabelText(/^Speed: .+ Change it$/)); await move('Speed', 'increment', 7); };

test('a correction can be gone through backwards, part by part, and comes out the same again', async () => {
  await open('Decision boundaries');
  expect(key('One step back').props.accessibilityState.disabled).toBe(true); // nothing to go back to
  expect(key('Start again from the beginning').props.accessibilityState.disabled).toBe(true);
  expect(line()).toBeNull();
  const seen = [model()];
  for (let k = 0; k < 9; k++) { await press(key('Next part')); seen.push(model()); } // one whole correction, and three parts of the second
  expect(told().props.children[0]).toBe('Correction 1 of 600');
  for (let k = 8; k >= 7; k--) { await press(key('One step back')); expect(model()).toBe(seen[k]); }
  await press(key('One step back')); // in front of the second correction: the model as it stands between the two
  expect(model()).toBe('The model at work. The model after 1 corrections.');
  for (let k = 6; k >= 1; k--) { await press(key('One step back')); expect(model()).toBe(seen[k]); }
  await press(key('One step back'));
  expect(model()).toBe(seen[0]);
  for (let k = 1; k < seen.length; k++) { await press(key('Next part')); expect(model()).toBe(seen[k]); }
}, 60000);

test('the line goes to any step, training goes on from there, and the start brings back the very beginning', async () => {
  await open('Decision boundaries', { untrained: true });
  await fast();
  await press(screen.getByText('Train'));
  await pass(60000);
  const end = () => screen.getByLabelText(/^Accuracy on new dots: .+ now\.$/).props.accessibilityLabel, first = end();
  expect(told().props.children[0]).toBe('Correction 600 of 600');
  expect(screen.getByText('What the training changed')).toBeTruthy();
  await move('Go to a step', 'decrement', 700); // all the way: the line stays, and so does the way forward
  expect(told().props.children[0]).toBe('Correction 0 of 600');
  await move('Go to a step', 'increment', 600);
  const days = JSON.stringify(stored('journey').days);
  await move('Go to a step', 'decrement', 200);
  expect(told().props.children[0]).toBe('Correction 400 of 600');
  expect(screen.getByText(/gone back/)).toBeTruthy();
  expect(screen.queryByText('What the training changed')).toBeNull();
  await press(screen.getByText('Go on'));
  await pass(60000);
  expect(end()).toBe(first); // the same numbers as the first time
  expect(JSON.stringify(stored('journey').days)).toBe(days); // and it is counted as one training, not as two
  await press(key('Start again from the beginning'));
  expect(screen.getByText('Train')).toBeTruthy();
  expect(line()).toBeNull();
  await press(screen.getByText('Train'));
  await pass(90000);
  expect(end()).toBe(first);
}, 120000);

test('early models, the neuron and one without a view go back as well', async () => {
  await open('Maze');
  const seen = [model()];
  for (let k = 0; k < 8; k++) { await press(key('Next part')); seen.push(model()); }
  for (let k = 0; k < 12; k++) await press(key('One step back'));
  expect(model()).toBe(seen[0]);
  await open('One neuron');
  await press(key('Next part'));
  const words = screen.getByText(/goes in\. Its size is/).props.children;
  for (let k = 0; k < 7; k++) await press(key('Next part'));
  for (let k = 0; k < 8; k++) await press(key('One step back'));
  expect(screen.getByText(words)).toBeTruthy();
  await press(key('One step back'));
  expect(screen.getByText('Train')).toBeTruthy();
  await open('Three kinds of flower');
  await tab('Design');
  await press(screen.getByText('Nearest flower')); await press(screen.getByText('Start with these'));
  await press(key('One step'));
  expect(screen.getByText('Again, new luck')).toBeTruthy();
  await press(key('One step back'));
  expect(screen.getByText('Train')).toBeTruthy();
}, 60000);

test('the digits: back part by part, along the line, and to the beginning', async () => {
  await open('Handwritten digits');
  const seen = [model()];
  for (let k = 0; k < 8; k++) { await press(key('Next part')); seen.push(model()); }
  await press(key('One step back')); expect(model()).toBe(seen[7]);
  await press(key('One step back'));
  for (let k = 6; k >= 1; k--) { await press(key('One step back')); expect(model()).toBe(seen[k]); }
  await press(screen.getByText('Go on')); await pass(30000);
  await press(screen.getByText('Pause'));
  await move('Go to a step', 'decrement', 10);
  expect(screen.getByText(/gone back/)).toBeTruthy();
  await tab('Scores'); expect(screen.getByText(/^As it was after/)).toBeTruthy(); await tab('Watch');
  await press(key('Start again from the beginning'));
  expect(model()).toBe(seen[0]);
}, 60000);

test('the puzzle starts again from its first attempt', async () => {
  await open('River crossing');
  for (let k = 0; k < 4; k++) await press(key('Skip'));
  await press(key('Start again from the beginning'));
  expect(screen.getByText('Attempt 1')).toBeTruthy();
  expect(key('Back').props.accessibilityState.disabled).toBe(true);
  expect(screen.getByText('Play')).toBeTruthy();
});

test('what is not needed makes room: the speed folds up by itself, the words when it has begun, the drawing when asked', async () => {
  await open('Decision boundaries');
  expect(screen.queryByLabelText('Speed', { exact: true })).toBeNull();
  await press(screen.getByLabelText('Speed: Fast. Change it'));
  await move('Speed', 'decrement');
  expect(screen.getByLabelText('Speed: Steady. Close')).toBeTruthy();
  await pass(7000);
  expect(screen.queryByLabelText('Speed', { exact: true })).toBeNull();
  await press(screen.getByLabelText('Speed: Steady. Change it')); await press(screen.getByLabelText('Speed: Steady. Close'));
  expect(screen.queryByLabelText('Speed', { exact: true })).toBeNull();
  // the words about the picture are open before it begins, and can be opened again
  expect(screen.getByText(/thick lines are large weights/)).toBeTruthy();
  await press(key('Next part'));
  expect(screen.queryByText(/thick lines are large weights/)).toBeNull();
  await press(screen.getByText('What do I see here?'));
  expect(screen.getByText(/thick lines are large weights/)).toBeTruthy();
  // the drawing folds away, and that is remembered
  await press(screen.getByLabelText('Fold the drawing away: more room below'));
  expect(screen.queryByLabelText(/^The model at work/)).toBeNull();
  expect(stored('tries').kept.folded).toBe(true);
  await press(screen.getByLabelText('Show the drawing again'));
  expect(model()).toBeTruthy();
  // the settings have the whole panel
  await tab('Design');
  expect(screen.queryByLabelText(/^The model at work/)).toBeNull();
  expect(screen.queryByText('Go on')).toBeNull();
}, 60000);

test('on its side the drawing stands alone on the left, and the graph and the numbers beside it', async () => {
  const { Dimensions } = require('react-native'), { act } = require('@testing-library/react-native'), before = Dimensions.get('window');
  const at = (width, height) => act(async () => { Dimensions.set({ window: { ...before, width, height }, screen: { ...before, width, height } }); });
  await at(844, 390);
  for (const name of ['One neuron', 'Decision boundaries', 'River crossing']) {
    await open(name);
    expect(screen.queryByLabelText(/^Fold the drawing away/)).toBeNull();
    if (name !== 'River crossing') expect(screen.getAllByLabelText(/^(Accuracy on new dots|Average miss on new houses): .+ now\.$/).length).toBe(1);
  }
  await at(before.width, before.height);
}, 60000);

test('the younger classes can start again and go back too, without the rest', async () => {
  await open('Guess the price', { learner: { ...LEARNER, grade: '3', level: 'new' } });
  await press(key('One step')); await press(key('One step'));
  await press(key('One step back'));
  expect(screen.queryByLabelText(/^Speed: /)).toBeNull();
  await press(key('Start again from the beginning'));
  expect(screen.getByText('Go!')).toBeTruthy();
});

test('how many steps there are is said only where it is known', async () => {
  await open('Deciding by questions');
  expect(screen.getByText('7 questions')).toBeTruthy();
  for (let k = 0; k < 4; k++) await press(key('Next part'));
  expect(told().props.children[0]).toBe('Question 1 of 7');
  await open('Finding groups');
  for (let k = 0; k < 2; k++) await press(key('Next part'));
  expect(screen.getByText(/^Step 1$/)).toBeTruthy();
});
