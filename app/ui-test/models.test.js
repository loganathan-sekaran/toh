// Every trained model is tested, kept and compared: see Models.js.
import { fireEvent, screen } from '@testing-library/react-native';
import { LEARNER, openLesson, pass, press, start, stored, tab } from './app';

afterEach(() => { jest.useRealTimers(); });
const open = async (name, more = {}) => { await start({ settings: { sound: false }, ...more }); await openLesson(name); await tab('Watch'); };
const move = async (label, actionName, times = 1) => { for (let k = 0; k < times; k++) await fireEvent(screen.getByLabelText(label, { exact: true }), 'accessibilityAction', { nativeEvent: { actionName } }); await pass(50); };
const fast = async () => { const speed = screen.queryByLabelText(/^Speed: .+ Change it$/); if (speed) await press(speed); await move('Speed', 'increment', 7); };
const finish = async () => { for (let k = 0; k < 300 && screen.queryByText('Pause'); k++) await pass(1000); await pass(5000); }; // the last part of a correction leaves time to read it
const train = async (go) => { await fast(); await press(screen.getByText(go)); await finish(); };
const kept = (lesson) => stored('tries').kept.models[lesson];

test('one neuron: a training is tested and kept, the advice trains a better one, and both stand side by side', async () => {
  await open('One neuron');
  await tab('Design');
  await move('Learning rate', 'decrement', 3);
  expect(screen.getByText('all 30 houses')).toBeTruthy(); expect(screen.getByText('100 corrections = 100 epochs')).toBeTruthy();
  await press(screen.getByText('Start with these'));
  await train('Train');
  expect(screen.getByText('Test of model 1')).toBeTruthy();
  expect(screen.getByText('This is the first model here. The next ones are compared with it.')).toBeTruthy();
  expect(screen.getByText('It was still learning when it stopped')).toBeTruthy();
  expect(kept('line')).toHaveLength(1);
  await press(screen.getByText('Try Length: 200 corrections = 200 epochs'));
  expect(screen.getByText('Pause')).toBeTruthy(); // it trains at once
  await pass(4000); // and does not go through the first corrections part by part again
  expect(screen.getByText('Test of model 2')).toBeTruthy();
  expect(screen.getByText('Test of model 2')).toBeTruthy();
  expect(screen.getByText(/^An improvement: it is better than the best one before it, model 1 \(/)).toBeTruthy();
  await press(screen.getByText('Compare my 2 models ›'));
  expect(screen.getByText(/^Model 2 is the best so far: /)).toBeTruthy();
  expect(screen.getByLabelText('The accuracy of your last 2 models, in the order of their training')).toBeTruthy();
  expect(screen.getAllByLabelText(/^Model \d: /).map((e) => e.props.accessibilityLabel.slice(0, 7))).toEqual(['Model 2', 'Model 1']);
  // the one in use on other data
  await press(screen.getByText('Test model 2 on other new data')); await press(screen.getByText('Test model 2 on other new data'));
  expect(screen.getByText(/^This test: .+% right, average miss/)).toBeTruthy(); expect(screen.getByText(/^An earlier one: /)).toBeTruthy();
  // another one is opened again: it comes out as it was, and is not kept twice
  await press(screen.getByLabelText(/^Model 1: /));
  expect(screen.getByText('All its settings')).toBeTruthy(); expect(screen.getByText(/^On the examples it learned from: /)).toBeTruthy();
  await press(screen.getByText('Open this model')); await pass(3000);
  expect(screen.getByText('Test of model 1')).toBeTruthy(); expect(screen.queryByText('Pause')).toBeNull();
  expect(kept('line')).toHaveLength(2);
  // and deleted, but not by a single tap
  await tab('Scores');
  await press(screen.getByLabelText(/^Model 2: /));
  await press(screen.getByText('Delete')); expect(kept('line')).toHaveLength(2);
  await press(screen.getByText('Yes, delete it')); expect(kept('line').map((m) => m.n)).toEqual([1]);
}, 120000);

test('the models are still there after the app was closed, and a worse one is called worse', async () => {
  await open('Deciding by questions');
  await train('Start asking');
  await tab('Design'); await move('Questions it may ask', 'decrement', 2);
  await press(screen.getByText('Start with these')); await train('Start asking');
  expect(screen.getByText(/^Not an improvement: it is worse than the best one before it, model 1/)).toBeTruthy();
  expect(screen.getByText('"questions" made it worse')).toBeTruthy();
  await start({ settings: { sound: false }, again: true });
  await openLesson('Deciding by questions'); await tab('Scores'); await press(screen.getByText('My models'));
  expect(screen.getByText(/^Model 1 is the best so far/)).toBeTruthy();
  expect(screen.getByLabelText(/^Model 2: .+ Worse\. Questions: 1$/)).toBeTruthy();
  // models for another task are not mixed in
  await tab('Design'); await press(screen.getByText('Two sides')); await press(screen.getByText('Start with these')); await train('Start asking');
  await press(screen.getByText('Compare my models ›'));
  expect(screen.getByText('2 more models were trained for another task. They show when you train for that task again.')).toBeTruthy();
}, 120000);

test('a model can be tested and kept before its training is over', async () => {
  await open('Decision boundaries');
  await tab('Scores'); await press(screen.getByText('My models'));
  expect(screen.getByText('No model yet')).toBeTruthy();
  await tab('Watch'); await press(screen.getByText('Train')); await pass(41000); await press(screen.getByText('Pause'));
  await tab('Scores'); await press(screen.getByText('Test and keep the model as it is now'));
  expect(kept('boundary')).toHaveLength(1); expect(kept('boundary')[0].steps).toBeLessThan(600);
}, 60000);

test('the digits and a puzzle: kept, compared and opened again', async () => {
  await open('Handwritten digits'); await train('Train');
  expect(screen.getByText('Test of model 1')).toBeTruthy();
  await tab('Design'); await move('Training length (epochs)', 'decrement', 2); expect(screen.getByText('150 corrections = 2 epochs')).toBeTruthy();
  await press(screen.getByText('Train from scratch')); await train('Train');
  await press(screen.getByText('Compare my 2 models ›'));
  await press(screen.getByLabelText(/^Model 1: /)); await press(screen.getByText('Open this model'));
  for (let k = 0; k < 400 && screen.queryByText(/^Getting the model back/); k++) await pass(100);
  expect(screen.getByText('Test of model 1')).toBeTruthy(); expect(kept('digits')).toHaveLength(2);
  await open('River crossing'); await train('Play');
  expect(screen.getByText('Test of model 1')).toBeTruthy();
  await tab('Design'); await move('Learning rate', 'increment'); await press(screen.getByText('Train again')); await fast(); await finish();
  await press(screen.getByText('Compare my 2 models ›'));
  await press(screen.getByLabelText(/^Model 1: /)); await press(screen.getByText('Open this model'));
  for (let k = 0; k < 400 && screen.queryByText(/^Getting the model back/); k++) await pass(100);
  expect(screen.getByText('Test of model 1')).toBeTruthy(); expect(kept('river')).toHaveLength(2);
}, 240000);

test('the younger classes train without all this', async () => {
  await open('Guess the price', { learner: { ...LEARNER, grade: '3', level: 'new' } });
  await press(screen.getByText('Go!')); await finish();
  expect(screen.queryByText(/^Test of model/)).toBeNull(); expect((stored('tries').kept.models || {}).line).toBeUndefined();
}, 60000);
