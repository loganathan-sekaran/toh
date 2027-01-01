// The order inside a lesson: the lesson, then its quiz, then its labs, then what goes deeper. And a
// lesson opens on a menu of these steps. The training has its own file: training.test.js.
import { screen } from '@testing-library/react-native';
import { LABS_DONE, back, heard, openLesson, pass, press, speak, start, stored } from './app';

afterEach(() => { jest.useRealTimers(); });

const UNREAD = { 'ai-tutor:reads': { done: {} } };
const tabNamed = (name) => screen.getByRole('tab', { name });
const disabled = (label) => screen.getByLabelText(label).props.accessibilityState.disabled;

test('a new lesson: the quiz and the labs are locked and say what they wait for, and reading it to its end opens the quiz', async () => {
  await start({ settings: { sound: true, effects: 'off', stars: 1 }, extra: UNREAD });
  await openLesson('The basics', 'keep');
  // the menu shows its steps before it is begun, and nothing is read behind it
  expect(screen.getByText('These are the steps of this lesson, in their order.')).toBeTruthy();
  expect(disabled('Take the quiz. Opens when the lesson is read to its end.')).toBe(true);
  await pass(3000);
  expect(heard()).toEqual([]);
  await press(screen.getByLabelText('Start the lesson. Read it to its end: then the quiz opens.'));
  expect(tabNamed('Quiz, locked')).toBeTruthy();
  expect(tabNamed('Lab, locked')).toBeTruthy();
  // a locked tab does not open. It says what it waits for, and that stays until it is closed
  await press(tabNamed('Quiz, locked'));
  expect(screen.queryByText('Question 1 of 6')).toBeNull();
  expect(screen.getByText('Opens when the lesson is read to its end.')).toBeTruthy();
  await pass(60000);
  expect(screen.getByText('Opens when the lesson is read to its end.')).toBeTruthy();
  await press(tabNamed('Lab, locked'));
  expect(screen.getByText('Opens after the lesson and its quiz.')).toBeTruthy();
  await press(screen.getByLabelText('Close this note'));
  expect(screen.queryByText('Opens after the lesson and its quiz.')).toBeNull();
  // read to its end
  expect(stored('reads').done.basics).toBeUndefined();
  for (let page = 0; page < 8; page++) await press(screen.getByLabelText('Next page'));
  await speak(12);
  await pass(60000);
  expect(screen.getByText(/^You have finished this lesson/)).toBeTruthy();
  expect(stored('reads').done.basics).toBe(true);
  // now the quiz is open, and the labs wait for it
  expect(tabNamed('Lab, locked')).toBeTruthy();
  await press(tabNamed('Quiz'));
  await pass(400);
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
  await press(tabNamed('Lab, locked'));
  expect(screen.getByText('Opens when the quiz has one star.')).toBeTruthy();
});

test('a lesson that was read before opens on its menu, and does not begin to read', async () => {
  await start({ settings: { sound: true, effects: 'off', stars: 1 }, extra: { ...UNREAD, 'ai-tutor:progress': { basics: { right: 6, of: 6 } } } });
  heard();
  await openLesson('The basics', 'keep');
  expect(screen.getByText('What would you like to do?')).toBeTruthy();
  await pass(5000);
  expect(heard()).toEqual([]); // nothing is read behind the menu
  // its steps in their order, each with how it stands
  expect(screen.getByLabelText('Take the lesson again. Read to its end.')).toBeTruthy();
  expect(screen.getByLabelText('Take the quiz again. Best: 6 of 6, 3 of 3 stars.')).toBeTruthy();
  expect(disabled('Go to the labs. 0 of 3 labs passed.')).toBe(false);
  expect(disabled('Take the deep dive quiz. Opens when the quiz and the labs are done.')).toBe(true);
  // the labs are the step to take
  await press(screen.getByLabelText('Go to the labs. 0 of 3 labs passed.'));
  await pass(400);
  expect(screen.queryByText('What would you like to do?')).toBeNull();
  expect(screen.getByText('Is it AI, and how does it learn?')).toBeTruthy();
  // opened again, the menu is there again
  await back();
  heard();
  await openLesson('The basics', 'keep');
  expect(screen.getByText('What would you like to do?')).toBeTruthy();
  await pass(3000);
  expect(heard()).toEqual([]);
  // a tab leads out of the menu as well
  await press(tabNamed('Quiz'));
  await pass(400);
  expect(screen.queryByText('What would you like to do?')).toBeNull();
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
});

test('with the quiz and the labs done, the menu offers the deep dive quiz and leads straight into it', async () => {
  await start({ settings: { sound: false, stars: 1 }, extra: { ...LABS_DONE, 'ai-tutor:progress': { basics: { right: 6, of: 6 } } } });
  await openLesson('The basics', 'keep');
  expect(screen.getByLabelText('Go to the labs. 3 of 3 labs passed.')).toBeTruthy();
  expect(disabled('Take the deep dive quiz. Harder questions, double points.')).toBe(false);
  await press(screen.getByLabelText('Take the deep dive quiz. Harder questions, double points.'));
  await pass(600);
  expect(screen.getByText('Deep dive question 1 of 5')).toBeTruthy();
  // a lesson with an advanced lab has that step too, after the regular labs
  await back();
  await start({ settings: { sound: false, stars: 1 }, extra: { ...LABS_DONE, 'ai-tutor:progress': { cleaning: { right: 6, of: 6 } } } });
  await openLesson('Cleaning data', 'keep');
  await press(screen.getByLabelText(/^Take the advanced lab\./));
  await pass(400);
  expect(screen.getByText('Clean a dataset')).toBeTruthy();
});

test('a lesson that is being read again offers to go on where it was, and "Take the lesson again" starts at its first idea', async () => {
  await start({ settings: { sound: true, effects: 'off', stars: 1 }, extra: { 'ai-tutor:progress': { basics: { right: 6, of: 6 } }, 'ai-tutor:journey': { places: { basics: { idea: 3, line: 0 } } } } });
  await openLesson('The basics', 'keep');
  await press(screen.getByLabelText('Go on with the lesson. You were at idea 5 of 10.'));
  await pass(600);
  expect(screen.getByText('5/10')).toBeTruthy();
  // one that is at its beginning
  await start({ settings: { sound: true, effects: 'off', stars: 1 }, extra: { 'ai-tutor:progress': { data: { right: 6, of: 6 } } } });
  await openLesson('Data and datasets', 'keep');
  await press(screen.getByLabelText('Take the lesson again. Read to its end.'));
  await pass(600);
  expect(screen.getByText(/^1 of \d+$/)).toBeTruthy();
});
