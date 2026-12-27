// A badge, a goal or a rank is celebrated on a screen of its own, which stays until the learner goes on.
import { screen } from '@testing-library/react-native';
import { PRACTICE } from '../practice';
import { openLesson, pass, press, start, stored, tab } from './app';

jest.mock('../practice', () => {
  const real = jest.requireActual('../practice');
  const written = (round) => round.every((q) => typeof real.PRACTICE[q.from.lesson][q.from.index] !== 'function');
  return { ...real, buildRound: (...given) => { for (let k = 0; k < 200; k++) { const round = real.buildRound(...given); if (written(round)) return round; } return real.buildRound(...given); } };
});

beforeAll(() => { global.celebrations = 'keep'; });
afterAll(() => { global.celebrations = undefined; });
afterEach(() => { jest.useRealTimers(); });

const BANK = Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function');
const textOf = (node) => (typeof node === 'string' ? node : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
async function answerRight() {
  const radios = screen.getAllByRole('radio'), ask = screen.getAllByRole('header').map(textOf).find((t) => BANK.some((q) => q.ask === t)), question = BANK.find((q) => q.ask === ask);
  await press(radios[radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)))]);
  await press(screen.getByText(/^Check answer [A-D]$/));
}

test('what was earned waits for the end of the quiz, then stays on its own screen until Continue', async () => {
  await start({ settings: { sound: false, goal: 30 } });
  await openLesson('The basics');
  await tab('Quiz');
  // the goal of 30 points is reached with the third right answer, in the middle of the quiz: nothing interrupts
  for (let i = 0; i < 5; i++) { await answerRight(); await press(screen.getByText('Next question')); }
  await pass(3000);
  expect(stored('journey').goalDay).toBeTruthy();
  expect(screen.queryByText('Goal reached')).toBeNull();
  expect(screen.queryByText('Continue')).toBeNull();
  await answerRight();
  await press(screen.getByText('See my score'));
  await pass(2000);
  // now the celebrations come, one screen each, and none goes away by itself
  const first = screen.getByRole('header', { name: /^(Goal reached|New badge|2 new badges|\d+ new badges)/ });
  expect(first).toBeTruthy();
  await pass(120000);
  expect(screen.getByText('Continue')).toBeTruthy();
  const seen = [];
  for (let k = 0; k < 8 && screen.queryByText('Continue'); k++) {
    seen.push(textOf(screen.getAllByText(/^(Goal reached|New badge: .+|\d+ new badges|New rank: .+|.+ certificate)$/)[0]));
    await press(screen.getByText('Continue'));
  }
  expect(seen).toContain('Goal reached');
  expect(seen.some((title) => /badge/.test(title))).toBe(true); // the first quiz, and full marks
  expect(new Set(seen).size).toBe(seen.length); // each one once
  // after the last one the result of the quiz is there again
  expect(screen.queryByText('Continue')).toBeNull();
  expect(screen.getByText('All correct, Asha')).toBeTruthy();
});

test('"See my progress" on a celebration leads to the progress screen, and ends the celebrations', async () => {
  await start({ settings: { sound: false }, extra: { 'ai-tutor:progress': { basics: { right: 6, of: 6 } } } });
  await pass(3000);
  expect(screen.getByRole('header', { name: /new badges|New badge/ })).toBeTruthy();
  await press(screen.getByText('See my progress'));
  await pass(600);
  expect(screen.queryByText('Continue')).toBeNull();
  expect(screen.getByText('Your progress')).toBeTruthy();
});
