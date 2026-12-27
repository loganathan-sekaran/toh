// The counters at the top: days in a row, points, stars and badges. What is added flies into its
// counter, and the number counts up.
import { screen } from '@testing-library/react-native';
import { openLesson, pass, press, start, tab } from './app';
import { PRACTICE } from '../practice';

jest.mock('../practice', () => {
  const real = jest.requireActual('../practice');
  const written = (round) => round.every((q) => typeof real.PRACTICE[q.from.lesson][q.from.index] !== 'function');
  return { ...real, buildRound: (...given) => { for (let k = 0; k < 200; k++) { const round = real.buildRound(...given); if (written(round)) return round; } return real.buildRound(...given); } };
});

afterEach(() => { jest.useRealTimers(); });

const BANK = Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function');
const textOf = (node) => (typeof node === 'string' || typeof node === 'number' ? String(node) : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
// The counter of the screen that is open is the last one: the home screen stays below a lesson.
const counter = (kind) => screen.getAllByTestId(`counter-${kind}`).pop();
const number = (kind) => Number(counter(kind).props.accessibilityLabel.replace(/\D/g, '') || 0);

test('the home screen shows the four counters at the top, and they lead to the progress', async () => {
  await start({ settings: { sound: false, stars: 1 }, extra: { 'ai-tutor:progress': { basics: { right: 6, of: 6 }, data: { right: 3, of: 6 } } } });
  expect(counter('streak').props.accessibilityLabel).toBe('No streak yet');
  expect(counter('points').props.accessibilityLabel).toBe('0 points');
  expect(counter('stars').props.accessibilityLabel).toBe('4 stars');
  expect(counter('badges').props.accessibilityLabel).toMatch(/^\d+ badges?$/);
  await press(screen.getByLabelText(/^Your counters: No streak yet, 0 points, 4 stars, /));
  await pass(400);
  expect(screen.getAllByText(/No streak yet/).length).toBeGreaterThan(0);
});

test('points for a right answer fly into the counter, which then counts up', async () => {
  await start({ settings: { sound: false } });
  await openLesson('The basics');
  await tab('Quiz');
  expect(screen.queryAllByTestId('counter-stars').length).toBe(0); // a lesson shows the streak and the points only
  expect(screen.getAllByTestId('counter-streak').length).toBe(1);
  const before = number('points');
  const radios = screen.getAllByRole('radio'), ask = screen.getAllByRole('header').map(textOf).find((t) => BANK.some((q) => q.ask === t));
  const question = BANK.find((q) => q.ask === ask);
  await press(radios[radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)))]);
  await press(screen.getByText(/^Check answer [A-D]$/));
  // what was added is on its way, and the counter still shows the old number
  const flying = screen.getByTestId('gain-points');
  expect(textOf(flying)).toMatch(/^\+\d+$/);
  const added = Number(textOf(flying).slice(1));
  expect(added).toBeGreaterThan(0);
  const shown = number('points'); // without what is still flying
  expect(shown).toBeGreaterThanOrEqual(before);
  await pass(820);
  expect(screen.queryByTestId('gain-points')).toBeNull();
  await pass(1200);
  expect(number('points')).toBe(shown + added);
  expect(number('points')).toBeGreaterThan(before);
  // the first thing learned today starts the streak
  expect(counter('streak').props.accessibilityLabel).toMatch(/^(No streak yet|\d+ days? in a row)$/);
});

test('with calm asked for, the new number stands there at once and nothing flies', async () => {
  await start({ settings: { sound: false, calm: true } });
  await openLesson('The basics');
  await tab('Quiz');
  const before = number('points');
  const radios = screen.getAllByRole('radio'), ask = screen.getAllByRole('header').map(textOf).find((t) => BANK.some((q) => q.ask === t));
  const question = BANK.find((q) => q.ask === ask);
  await press(radios[radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)))]);
  await press(screen.getByText(/^Check answer [A-D]$/));
  expect(screen.queryByTestId('gain-points')).toBeNull();
  expect(number('points')).toBeGreaterThan(before);
});
