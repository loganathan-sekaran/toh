// While a model trains, the model itself is in view: its parts, the example that goes through it, and what each correction changes.
import { fireEvent, screen } from '@testing-library/react-native';
import { LEARNER, openLesson, pass, press, start, tab } from './app';
import { SEE } from '../core/atwork';
import { LESSONS } from '../path';

afterEach(() => { jest.useRealTimers(); });
const open = async (name, more = {}) => { await start({ settings: { sound: false }, ...more }); await openLesson(name); await tab('Watch'); };
const model = () => screen.queryByLabelText(/^The model at work\./), next = () => press(screen.getByLabelText('Next part'));

test('decision boundaries: a dot goes in, the error goes back, and after some parts the network is another one', async () => {
  await open('Decision boundaries');
  expect(model()).toBeTruthy();
  expect(screen.getByText(/thick lines are large weights/)).toBeTruthy();
  for (const words of [/We follow one blue dot/, /Each unit takes both numbers/, /^The output is 0\.69/, /The error is 0\.69 - 0 = 0\.69/, /The error goes back/, /goes from 0\.69 to 0\.66/]) { await next(); expect(screen.getByText(words)).toBeTruthy(); expect(model().props.accessibilityLabel).toMatch(words.source === '^The output is 0\\.69' ? /The output is/ : words); }
  await press(screen.getByText('Go on'));
  await pass(60000);
  expect(screen.getByText(/of its training dots are on the right side, after/)).toBeTruthy();
  expect(model().props.accessibilityLabel).toMatch(/after \d{3} corrections/);
}, 120000);

test('every model that has a view shows it, through a whole correction', async () => {
  for (const lesson of LESSONS.filter((l) => SEE[l.key])) {
    await open(new RegExp(`^${lesson.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\.`));
    for (let k = 0; k < 6; k++) { await next(); expect(screen.getByLabelText(lesson.key === 'clusters' ? /^Each dot is joined/ : /^The model at work\./)).toBeTruthy(); }
    jest.clearAllMocks();
  }
}, 240000);

test('a setting with nothing to look into shows its picture as before', async () => {
  await open('Three kinds of flower');
  await tab('Design');
  await press(screen.getByText('Nearest flower'));
  await press(screen.getByText('Start with these'));
  expect(model()).toBeNull();
  expect(screen.getByLabelText('One step')).toBeTruthy();
}, 60000);

test('handwritten digits: the network under Watch, the picture and its answers in the other parts', async () => {
  await open('Handwritten digits');
  for (const words of [/We follow one picture, a 0/, /Each filter slides/, /Each digit gets a chance/, /is missing/, /The error goes back/, /The chance of 0 goes from/]) { await next(); expect(screen.getByText(words)).toBeTruthy(); }
  await press(screen.getByText('Go on'));
  await pass(40000);
  expect(screen.getByText(/goes through it after every correction\. It now gets/)).toBeTruthy();
  await press(screen.getByText('Pause'));
  await tab('Test');
  expect(model()).toBeNull();
  await press(screen.getByText('Teach it this one'));
  await fireEvent(screen.getByRole('tab', { name: 'Watch' }), 'press'); await pass(300);
  expect(model()).toBeTruthy();
}, 120000);

test('river crossing: the network tries, the notebook practises, and the blame goes back while it studies', async () => {
  await open('River crossing');
  expect(screen.getByText('its move')).toBeTruthy();
  await press(screen.getByLabelText('Step'));
  await press(screen.getByLabelText('Skip'));
  await press(screen.getByLabelText('Step'));
  expect(screen.getByText('its notebook')).toBeTruthy();
  await press(screen.getByLabelText('Skip'));
  await press(screen.getByLabelText('Step')); await press(screen.getByLabelText('Step'));
  expect(screen.getByText('notebook')).toBeTruthy(); // what the notebook says is the right answer
}, 60000);

test('on a small phone the row of sizes makes room for the network of the tower', async () => {
  const { Dimensions } = require('react-native'), { act } = require('@testing-library/react-native'), before = Dimensions.get('window');
  const at = (width, height) => act(async () => { Dimensions.set({ window: { ...before, width, height }, screen: { ...before, width, height } }); });
  await open('Tower of Hanoi');
  expect(screen.getByLabelText('1 disc in progress')).toBeTruthy();
  await at(320, 568);
  expect(screen.queryByLabelText('1 disc in progress')).toBeNull();
  expect(model()).toBeTruthy();
  await tab('Scores');
  expect(screen.getByLabelText('1 disc in progress')).toBeTruthy();
  await at(before.width, before.height);
}, 60000);

test('the younger classes keep their one picture', async () => {
  await open('Guess the price', { learner: { ...LEARNER, grade: '3', level: 'new' } });
  expect(model()).toBeNull();
}, 60000);
