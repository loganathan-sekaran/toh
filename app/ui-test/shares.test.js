// Where the average blame of a correction comes from, shown at the moment when it is used: see Shares.js.
import { screen } from '@testing-library/react-native';
import { openLesson, pass, press, start, tab } from './app';

afterEach(() => { jest.useRealTimers(); });
const open = async (name) => { await start({ settings: { sound: false } }); await openLesson(name); await tab('Watch'); };
const next = async (times) => { for (let k = 0; k < times; k++) await press(screen.getByLabelText('Next part')); };
const TITLE = 'Where the average comes from';

test('one neuron: the blame of each house, all of them added up, and the division by 30', async () => {
  await open('One neuron');
  await next(5);
  expect(screen.queryByText(TITLE)).toBeNull();
  await next(1);
  expect(screen.getByText(TITLE)).toBeTruthy();
  expect(screen.getByLabelText('House 4: error -3.51, times size 2.49, is -8.74')).toBeTruthy(); // the house that was followed
  expect(screen.getAllByText('-134.06 ÷ 30 = -4.47').length).toBe(2); // in the card, and in the table of the whole correction
  expect(screen.getByText(/^Each of the 30 houses gives its own blame\. Added up that is -134\.06/)).toBeTruthy();
  expect(screen.getAllByLabelText(/^House \d+: error/).length).toBe(4);
  await press(screen.getByText('... and 26 more. Show all 30'));
  const all = screen.getAllByLabelText(/^House \d+: error/).map((e) => Number(e.props.accessibilityLabel.match(/is (-?[\d.]+)$/)[1]));
  expect(all.length).toBe(30);
  expect(all.reduce((a, b) => a + b, 0)).toBeCloseTo(-134.06, 1);
  await press(screen.getByText('Show fewer'));
  await next(1); // the numbers change: the card has done its work
  expect(screen.queryByText(TITLE)).toBeNull();
}, 60000);

test('a network: the shares of all dots in one weight, the average, the step of Adam and the new weight', async () => {
  await open('Decision boundaries');
  await next(5);
  expect(screen.queryByText(TITLE)).toBeNull();
  await next(1);
  expect(screen.getByText(/^We look at one weight\. Each of the 24 dots gives it a share/)).toBeTruthy();
  expect(screen.getByText('1.552 ÷ 24 = 0.065')).toBeTruthy();
  expect(screen.getByText('0.065 → 1.00')).toBeTruthy();
  expect(screen.getByText(/^0\.66\d - 0\.03 × 1\.00 = 0\.63\d$/)).toBeTruthy();
  await press(screen.getByText('... and 12 more. Show all 24'));
  await press(screen.getByText('Show fewer'));
  await press(screen.getByText('Go on')); await pass(9000);
  for (let k = 0; k < 40 && screen.queryByText(TITLE); k++) await pass(1000);
  expect(screen.queryByText(TITLE)).toBeNull(); // it goes fast now, and nothing of the kind is in the way
}, 60000);

test('the digits and the sentences use plain gradient descent, and word meanings are divided by the neighbours', async () => {
  await open('Handwritten digits'); await next(6);
  expect(screen.getByText('7.09 ÷ 16 = 0.44')).toBeTruthy();
  expect(screen.queryByText(/^-?[\d.]+ → /)).toBeNull();
  await open('Happy or sad'); await next(6);
  expect(screen.getByText('1.00 ÷ 8 = 0.13')).toBeTruthy();
  await open('Word meanings'); await next(6);
  expect(screen.getByText('Divided by the 43 neighbours of these words: the average, or gradient')).toBeTruthy();
}, 60000);
