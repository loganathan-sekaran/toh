// A lesson opens where it was left: on that page, at that sentence. Also after the app was closed.
import { screen } from '@testing-library/react-native';
import { back, heard, openLesson, pass, press, speak, start, stored } from './app';

afterEach(() => { jest.useRealTimers(); });
const spoken = () => heard().filter((text) => text !== '(stopped)');

// Reads the first page and two things of the second: its title and its first sentence.
async function intoPageTwo() {
  await openLesson('The basics');
  await speak(spoken().length); // the whole first page
  await pass(1000);
  expect(spoken()[0]).toBe('Learning from examples.');
  await speak(2);
  await pass(300);
}

test('the page and the sentence are written down while he reads', async () => {
  await start();
  await intoPageTwo();
  expect(stored('journey').places.basics).toEqual({ idea: 1, line: 2 });
});

test('leaving a lesson and opening it again goes on at the same sentence', async () => {
  await start();
  await intoPageTwo();
  await back();
  heard();
  await openLesson('The basics');
  expect(screen.getByText('2/9')).toBeTruthy();
  expect(spoken()[0]).toBe('A machine learns in a similar way.');
});

test('after the app was closed and opened again, the lesson goes on where it was', async () => {
  await start();
  await intoPageTwo();
  await start({ again: true });
  await openLesson('The basics');
  expect(screen.getByText('2/9')).toBeTruthy();
  const now = spoken();
  expect(now[0]).toBe('A machine learns in a similar way.');
  expect(now.join(' ')).not.toMatch(/Professor Pico/);
  // another lesson has its own place, the beginning
  await back();
  heard();
  await openLesson('Data and datasets');
  expect(spoken()[0]).toBe('Let us begin, Asha. What is data?');
});

test('a lesson that was read to its end begins at the beginning next time', async () => {
  await start();
  await openLesson('The basics');
  for (let page = 0; page < 8; page++) await press(screen.getByLabelText('Next page'));
  expect(stored('journey').places.basics.idea).toBe(8);
  heard();
  await start({ again: true });
  await openLesson('The basics');
  expect(screen.getByText('9/9')).toBeTruthy();
  await speak(spoken().length);
  await pass(2000);
  expect(screen.getByText('You have finished this lesson, Asha.')).toBeTruthy();
  expect(stored('journey').places.basics).toBeUndefined();
  await start({ again: true });
  await openLesson('The basics');
  expect(spoken()[0]).toBe('Let us begin, Asha. What is AI?');
});

test('a lesson that was read to its end and left begins again when it is opened once more', async () => {
  await start();
  await openLesson('The basics');
  for (let page = 0; page < 8; page++) await press(screen.getByLabelText('Next page'));
  await speak(spoken().length + 6);
  await pass(60000);
  expect(screen.getByText('You have finished this lesson, Asha.')).toBeTruthy();
  await back();
  await openLesson('The basics');
  await pass(300);
  expect(screen.queryByText('You have finished this lesson, Asha.')).toBeNull();
  expect(screen.queryByText('9/9')).toBeNull();
  expect(screen.getByText('1 of 9')).toBeTruthy();
  await pass(8000);
  expect(screen.queryByText('You have finished this lesson, Asha.')).toBeNull();
});

test('"Start again" forgets the place', async () => {
  await start();
  await intoPageTwo();
  await press(screen.getByLabelText('Start again from the beginning'));
  await pass(300);
  expect(stored('journey').places.basics.idea).toBe(0);
  await start({ again: true });
  await openLesson('The basics');
  expect(screen.queryByText('2/9')).toBeNull();
});
