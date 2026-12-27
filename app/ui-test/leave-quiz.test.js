// A quiz that is left: coming back opens the quiz again, from its first question.
import { screen } from '@testing-library/react-native';
import { back, openLesson, pass, press, start, stored, tab } from './app';

afterEach(() => { jest.useRealTimers(); });

const answerOne = async () => {
  await press(screen.getAllByRole('radio')[0]);
  await press(screen.getByText(/^Check answer [A-D]$/));
  await press(screen.getByText('Next question'));
};
const quizShown = () => (screen.getByRole('tab', { name: 'Quiz' }).props['aria-selected'] ?? screen.getByRole('tab', { name: 'Quiz' }).props.accessibilityState?.selected);

test('leaving the lesson during the quiz and opening it again starts the quiz from question 1', async () => {
  await start({ settings: { sound: false } });
  await openLesson('The basics');
  await tab('Quiz');
  await answerOne(); await answerOne();
  expect(screen.getByText('Question 3 of 6')).toBeTruthy();
  await back();
  expect(stored('journey').quizzing).toEqual({ basics: true });
  await openLesson('The basics');
  expect(quizShown()).toBe(true);
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
  expect(screen.queryByText('Question 3 of 6')).toBeNull();
});

test('after the app was closed during the quiz, the lesson opens with the quiz, not with its ideas', async () => {
  await start({ settings: { sound: false } });
  await openLesson('The basics');
  await press(screen.getByLabelText('Next sentence'));
  await tab('Quiz');
  await answerOne();
  await start({ again: true });
  await openLesson('The basics');
  expect(quizShown()).toBe(true);
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
});

test('going back to the ideas by its tab is remembered too, and a finished quiz opens the ideas next time', async () => {
  await start({ settings: { sound: false } });
  await openLesson('The basics');
  await tab('Quiz');
  await tab('Ideas');
  expect(stored('journey').quizzing).toEqual({});
  await tab('Quiz');
  for (let i = 0; i < 6; i++) {
    await press(screen.getAllByRole('radio')[0]);
    await press(screen.getByText(/^Check answer [A-D]$/));
    await press(screen.getByText(i < 5 ? 'Next question' : /^See my score|^Try the/));
  }
  // a second try for what was missed, if any
  for (let i = 0; i < 6 && !screen.queryByText(/correct/i); i++) {
    await press(screen.getAllByRole('radio')[0]);
    await press(screen.getByText(/^Check answer [A-D]$/));
    await press(screen.getByText(/^Next question|^See my score/));
  }
  await pass(500);
  expect(stored('journey').quizzing).toEqual({});
});
