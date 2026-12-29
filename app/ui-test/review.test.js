// Looking at the last quiz again: which questions were missed, with the reasons. And the best score stays.
import { screen } from '@testing-library/react-native';
import { PRACTICE } from '../practice';
import { back, openLesson, option, pass, press, start, stored, tab } from './app';

jest.mock('../practice', () => {
  const real = jest.requireActual('../practice');
  const written = (round) => round.every((q) => typeof real.PRACTICE[q.from.lesson][q.from.index] !== 'function');
  return { ...real, buildRound: (...given) => { for (let k = 0; k < 200; k++) { const round = real.buildRound(...given); if (written(round)) return round; } return real.buildRound(...given); } };
});

afterEach(() => { jest.useRealTimers(); });

const BANK = Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function');
const textOf = (node) => (typeof node === 'string' ? node : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
const asked = () => screen.getAllByRole('header').map(textOf).find((t) => BANK.some((q) => q.ask === t));
// Answers the question shown, right or wrong, and goes on. Returns the question and the text of the choice.
async function answer(well) {
  const radios = screen.getAllByRole('radio'), ask = asked(), question = BANK.find((q) => q.ask === ask);
  const good = radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)));
  const pick = well ? good : (good + 1) % radios.length, chosen = question.options.find((o) => textOf(radios[pick]).includes(o.text));
  await press(radios[pick]);
  await press(screen.getByText(/^Check answer [A-D]$/));
  await press(screen.getByText(/^Next question|^See my score|^Try the/));
  return { ask, chosen };
}
// A whole quiz with the given questions wrong (counted from 0), wrong again on another try, to the score.
async function quiz(wrong = []) {
  const given = [];
  for (let i = 0; i < 6; i++) given.push(await answer(!wrong.includes(i)));
  for (let i = 0; i < wrong.length; i++) await answer(false);
  await pass(800);
  return given;
}
const toQuiz = async () => { await start({ settings: { sound: false } }); await openLesson('The basics'); await tab('Quiz'); };

test('after a quiz its questions can be looked at again, with what was answered and why it was wrong', async () => {
  await toQuiz();
  expect(screen.queryByLabelText(/^Review my last quiz/)).toBeNull(); // nothing to review before the first quiz
  const given = await quiz([1, 4]);
  expect(screen.getByText(/^4 of 6 correct/)).toBeTruthy();
  await press((await option('Review my answers')));
  // it opens at the first question that was missed
  expect(screen.getByText('Your last quiz')).toBeTruthy();
  expect(screen.getByText(/^Question 2 of 6\. You missed this one\./)).toBeTruthy();
  expect(asked()).toBe(given[1].ask);
  expect(screen.getByText(given[1].chosen.why)).toBeTruthy(); // the reason why the answer given was wrong
  expect(screen.getAllByRole('tab', { name: /, missed$/ }).length).toBe(2);
  expect(screen.getAllByRole('tab', { name: /, right$/ }).length).toBe(4);
  // moving through it, by the buttons and by the numbers
  await press(screen.getByText('‹ Before'));
  expect(screen.getByText(/^Question 1 of 6\. You got it right\./)).toBeTruthy();
  expect(asked()).toBe(given[0].ask);
  await press(screen.getByRole('tab', { name: 'Question 5, missed' }));
  expect(asked()).toBe(given[4].ask);
  await press(screen.getByText('Next ›'));
  await press(screen.getByText('Close the review'));
  // it closes to where it was opened from, and the score is one step back
  expect(screen.getByText('What comes next')).toBeTruthy();
  await press(screen.getByText('‹ Back to my score'));
  expect(screen.getByText(/^4 of 6 correct/)).toBeTruthy();
  // looking at it changes nothing that was scored
  expect(stored('progress').basics).toEqual({ right: 4, of: 6 });
});

test('the last quiz is still there after the app was closed, and a worse quiz does not lower the best score', async () => {
  await toQuiz();
  await quiz([2]);
  expect(stored('progress').basics).toEqual({ right: 5, of: 6 });
  await press((await option('Take the quiz again')));
  const given = await quiz([0, 1, 2]);
  expect(stored('progress').basics).toEqual({ right: 5, of: 6 }); // the best one stays
  expect(stored('quizzes').basics).toMatchObject({ right: 3, of: 6 }); // the last one is what can be looked at
  await start({ again: true });
  await openLesson('The basics');
  await tab('Quiz');
  await press(screen.getByLabelText('Review my last quiz: 3 of 6 correct'));
  expect(screen.getByText(/Your best stays 5 of 6\./)).toBeTruthy();
  expect(asked()).toBe(given[0].ask);
  // a better quiz replaces both
  await press(screen.getByRole('tab', { name: 'Question 6, right' }));
  await press(screen.getByText('Close the review'));
  await quiz([]);
  expect(stored('progress').basics).toEqual({ right: 6, of: 6 });
  expect(stored('quizzes').basics).toMatchObject({ right: 6, of: 6 });
});

test('leaving the lesson closes the review, and the daily mix keeps none', async () => {
  await toQuiz();
  await quiz([3]);
  await press((await option('Review my answers')));
  await back();
  await openLesson('The basics');
  expect(screen.queryByText('Your last quiz')).toBeNull();
  expect(Object.keys(stored('quizzes'))).toEqual(['basics']);
});

test('from a question, in the review or right after answering, a button leads to the part of the lesson that explains it', async () => {
  const { CONCEPTS } = require('../concepts');
  const ideaOf = (ask) => BANK.find((q) => q.ask === ask).idea, placeOf = (ask) => CONCEPTS.basics.findIndex((k) => k.term === ideaOf(ask));
  const selected = (name) => { const t = screen.getByRole('tab', { name }).props; return t['aria-selected'] ?? (t.accessibilityState || {}).selected; };
  await toQuiz();
  // right after an answer was checked
  const first = asked();
  expect(screen.queryByLabelText(/^See where this is explained/)).toBeNull(); // not before the answer is given
  const radios = screen.getAllByRole('radio');
  await press(radios[0]);
  await press(screen.getByText(/^Check answer [A-D]$/));
  await press(screen.getByLabelText(`See where this is explained: ${ideaOf(first)}`));
  await pass(600);
  expect(selected('Ideas')).toBe(true);
  expect(screen.getByText(new RegExp(`^${placeOf(first) + 1}(/| of )${CONCEPTS.basics.length}$`))).toBeTruthy();
  // the quiz is still where it was
  await tab('Quiz');
  expect(asked()).toBe(first);
  await press(screen.getByText('Next question'));
  for (let i = 1; i < 6; i++) await answer(i !== 3);
  await answer(true); // another try at what was missed
  if (screen.queryByText(/^Check|^Next question/)) await answer(true);
  await pass(800);
  // and from the review, which opens at the question that was missed at first
  await press((await option('Review my answers')));
  expect(screen.getByText(/You got it right on another try\. At first you chose: /)).toBeTruthy();
  const missed = asked();
  await press(screen.getByLabelText(`See where this is explained: ${ideaOf(missed)}`));
  await pass(600);
  expect(selected('Ideas')).toBe(true);
  expect(screen.getByText(new RegExp(`^${placeOf(missed) + 1}(/| of )${CONCEPTS.basics.length}$`))).toBeTruthy();
  await tab('Quiz');
  expect(screen.getByText('Your last quiz')).toBeTruthy(); // the review is still open at that question
  expect(asked()).toBe(missed);
});
