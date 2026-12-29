// From one screen to another: each step moves in its own way, with a sound of the same kind.
import { StyleSheet } from 'react-native';
import { screen } from '@testing-library/react-native';
import { PRACTICE } from '../practice';
import { LABS } from '../labs';
import { LABS_DONE, back, openLesson, pass, press, start, tab } from './app';

const mockPlayed = []; // the names of the sounds that were asked for
jest.mock('../sounds', () => ({ sound: (name) => { mockPlayed.push(name); }, soundsOn: () => false }));
jest.mock('../practice', () => {
  const real = jest.requireActual('../practice');
  const written = (round) => round.every((q) => typeof real.PRACTICE[q.from.lesson][q.from.index] !== 'function');
  return { ...real, buildRound: (...given) => { for (let k = 0; k < 200; k++) { const round = real.buildRound(...given); if (written(round)) return round; } return real.buildRound(...given); } };
});
afterEach(() => { jest.useRealTimers(); });

const BANK = Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function');
const textOf = (node) => (typeof node === 'string' ? node : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
// The sounds since the last call.
const played = () => mockPlayed.splice(0);
async function answer(right) {
  const radios = screen.getAllByRole('radio'), ask = screen.getAllByRole('header').map(textOf).find((t) => BANK.some((q) => q.ask === t)), question = BANK.find((q) => q.ask === ask);
  const good = radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)));
  await press(radios[right ? good : (good + 1) % radios.length]); await press(screen.getByText(/^Check answer/)); await pass(400);
}
// Where something stands in a move: the first style above it that is not at its place, or null.
function movedBy(element) {
  for (let up = element; up; up = up.parent) {
    const style = StyleSheet.flatten(up.props && up.props.style) || {}, moves = Array.isArray(style.transform) ? Object.assign({}, ...style.transform) : {};
    if (moves.translateX || moves.translateY || (moves.scale !== undefined && moves.scale !== 1)) return moves;
  }
  return null;
}

test('into a lesson, from tab to tab and back again: each has its own sound', async () => {
  await start({ settings: { sound: false, effects: 'soft' }, extra: LABS_DONE });
  played();
  await openLesson('The basics', 'keep');
  expect(played()).toContain('dive');
  await press(screen.getByTestId('flow-lesson')); await pass(400);
  expect(played()).toEqual(['slide']);
  await tab('Quiz');
  expect(played()).toEqual(['slide']);
  await tab('Quiz'); // already there
  expect(played()).toEqual([]);
  await tab('Ideas');
  expect(played()).toContain('slide');
  await back();
  expect(played()).toContain('back');
  await press(screen.getByText('Settings')); await pass(400);
  expect(played()).toEqual(['open']);
});

test('through a quiz: the next question turns like a page, the missed ones come back, and the score pops up', async () => {
  await start({ settings: { sound: false, effects: 'soft' }, extra: LABS_DONE });
  await openLesson('The basics'); await tab('Quiz');
  await answer(true); played();
  await press(screen.getByText('Next question'));
  // it begins at the right. That it arrives is not seen here: the phone itself moves it
  expect(movedBy(screen.getByText('Question 2 of 6')).translateX).toBeGreaterThan(100);
  await pass(600);
  expect(played()).toEqual(['turn']);
  for (let i = 1; i < 5; i++) { await answer(true); await press(screen.getByText('Next question')); await pass(300); }
  await answer(false); played();
  await press(screen.getByText('Try the missed one again'));
  expect(movedBy(screen.getByText('Another try: question 1 of 1')).translateX).toBeLessThan(-100);
  await pass(600);
  expect(played()).toEqual(['retry']);
  await answer(true); played();
  await press(screen.getByText('See my score'));
  expect(movedBy(screen.getByLabelText('Your score: 6 of 6')).scale).toBeLessThan(0.8);
  await pass(3000);
  expect(played()[0]).toBe('perfect');
  await press(screen.getByText('Continue ›'));
  expect(movedBy(screen.getByText('What comes next')).translateY).toBeGreaterThan(20);
  await pass(600);
  expect(played()).toEqual(['rise']);
  await press(screen.getByText('‹ Back to my score')); await pass(400);
  expect(played()).toEqual(['back']);
});

test('a lab is dived into, its cards turn, its result has a tune, and the list comes back from the left', async () => {
  await start({ settings: { sound: false, effects: 'soft', stars: 0 } });
  await openLesson('Rules or learning?'); await tab('Lab'); played();
  const task = LABS.rules.tasks[1];
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/)); await pass(400);
  expect(played()).toEqual(['dive']);
  for (let k = 0; k < task.cards.length; k++) {
    const card = task.cards.find((one) => screen.queryByText(one.text));
    await press(screen.getByRole('radio', { name: new RegExp(`: ${task.bins[card.bin]}$`) })); await pass(300); played();
    await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); await pass(300);
    expect(played()[0]).toBe(k < task.cards.length - 1 ? 'turn' : 'perfect');
  }
  await pass(3000); played();
  await press(screen.getByLabelText('Back to the labs of this lesson')); await pass(400);
  expect(played()).toEqual(['back']);
});

test('with calm asked for, everything stands at its place at once', async () => {
  await start({ settings: { sound: false, effects: 'off', calm: true }, extra: LABS_DONE });
  await openLesson('The basics'); await tab('Quiz');
  await answer(true);
  await press(screen.getByText('Next question'));
  expect(movedBy(screen.getByText('Question 2 of 6'))).toBeNull();
});
