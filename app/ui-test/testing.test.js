// The testing mode: everything is open at once, for trying the app out. It is only in the testing version of
// the app, where Settings turns it off. The version for learners knows nothing of it.
import { screen } from '@testing-library/react-native';
import { cardOf, openLesson, pass, press, start, stored, tab } from './app';

afterEach(() => { jest.useRealTimers(); delete process.env.EXPO_PUBLIC_EDITION; });
const UNREAD = { 'ai-tutor:reads': { done: {} } };

test('with testing mode on, every lesson, quiz and lab is open, also the advanced lab, and the home screen says so', async () => {
  await start({ settings: { sound: false, stars: 2, testing: true }, extra: UNREAD });
  expect(screen.getByLabelText('Testing mode is on: everything is open. Change it in Settings')).toBeTruthy();
  // a lesson far down the way, nothing done before it
  expect((await cardOf(/^Cleaning data\./)).props.accessibilityState.disabled).toBe(false);
  await openLesson('Cleaning data', 'keep');
  // its quiz and its labs are open without reading it
  await tab('Quiz');
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
  expect(screen.getByText(/^Deep dive quiz/)).toBeTruthy(); // the deep dive is offered at once
  await tab('Lab');
  const hard = screen.getByLabelText(/^Advanced lab: Weather records\..*Not tried yet$/);
  expect(hard.props.accessibilityState.disabled).toBe(false);
  await press(hard);
  expect(screen.getByText('Advanced lab: Weather records')).toBeTruthy();
});

test('Settings turns the testing mode off, and then the order of the lessons holds again', async () => {
  await start({ settings: { sound: false, stars: 1, testing: true }, extra: UNREAD });
  await press(screen.getByText('Settings'));
  await pass(400);
  await press(screen.getByLabelText('Goals settings'));
  await pass(300);
  expect(screen.getByText('Testing mode')).toBeTruthy();
  await press(screen.getByText('Off'));
  expect(stored('settings').testing).toBe(false);
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  expect(screen.queryByLabelText(/^Testing mode is on/)).toBeNull();
  expect((await cardOf(/^Cleaning data\./)).props.accessibilityState.disabled).toBe(true);
  await openLesson('The basics', 'keep');
  expect(screen.getByRole('tab', { name: 'Quiz, locked' })).toBeTruthy();
  // and it can be turned on again
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await press(screen.getByText('Settings'));
  await pass(400);
  await press(screen.getByLabelText('Goals settings'));
  await pass(300);
  await press(screen.getByText('On: all open'));
  expect(stored('settings').testing).toBe(true);
});

test('the version for learners has no testing mode, also when an earlier build had it switched on', async () => {
  process.env.EXPO_PUBLIC_EDITION = 'learner';
  await start({ settings: { sound: false, stars: 1, testing: true }, extra: UNREAD });
  expect(screen.queryByLabelText(/^Testing mode is on/)).toBeNull();
  expect((await cardOf(/^Cleaning data\./)).props.accessibilityState.disabled).toBe(true);
  await press(screen.getByText('Settings')); await pass(400);
  await press(screen.getByLabelText('Goals settings')); await pass(300);
  expect(screen.queryByText(/testing/i)).toBeNull();
  await press(screen.getByLabelText('Back to lessons')); await pass(600);
  // inside a lesson the order holds too: the quiz waits for the lesson, and the labs for the quiz
  await openLesson('The basics', 'keep');
  expect(screen.getByRole('tab', { name: 'Quiz, locked' })).toBeTruthy();
  expect(screen.getByRole('tab', { name: 'Lab, locked' })).toBeTruthy();
});
