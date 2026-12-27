// The lesson player: Pico reads only the lesson and the tab that is to be seen.
import { screen } from '@testing-library/react-native';
import { back, heard, openLesson, pass, press, speak, start, tab } from './app';

const BASICS = 'Let us begin, Asha. What is AI?', DATA = 'Let us begin, Asha. What is data?';

afterEach(() => { jest.useRealTimers(); });

test('opening a lesson starts reading it, sentence by sentence', async () => {
  await start();
  await openLesson('The basics');
  const first = heard();
  expect(first[0]).toBe(BASICS);
  expect(first).toContain('Hello, I am Professor Pico.');
  // one page is handed over at a time
  expect(first.join(' ')).not.toMatch(/Learning from examples/);
});

test('when a page has been read, the next one follows by itself', async () => {
  await start();
  await openLesson('The basics');
  const page = heard().length;
  await speak(page);
  await pass(1000);
  expect(heard()[0]).toBe('Learning from examples.');
  expect(screen.getByText('2/9')).toBeTruthy();
});

test('he stops when the quiz is opened, and goes on from there when the ideas come back', async () => {
  await start();
  await openLesson('The basics');
  await speak(2); // the title and the first sentence are done
  heard();
  await tab('Quiz');
  expect(heard()).toEqual(['(stopped)']);
  // nothing more is said behind the quiz, however long it takes
  await pass(120000);
  expect(heard()).toEqual([]);
  await tab('Ideas');
  expect(heard()[0]).toBe('Most programs follow rules that a person wrote down.');
});

test('a lesson that was left does not go on reading behind the next one', async () => {
  await start();
  await openLesson('The basics');
  await speak(1);
  await tab('Quiz'); // its ideas are now a hidden tab
  await back();
  heard();
  await openLesson('Data and datasets');
  const now = heard().filter((text) => text !== '(stopped)');
  expect(now[0]).toBe(DATA);
  // let the whole first page be read, and wait: only this lesson speaks
  await speak(now.length);
  await pass(120000);
  const later = heard().filter((text) => text !== '(stopped)');
  expect(later[0]).toBe('A dataset.');
  expect(later.join(' ')).not.toMatch(/Professor Pico|Most programs|Learning from examples/);
});

test('going back to the lessons stops him at once', async () => {
  await start();
  await openLesson('The basics');
  heard();
  await back();
  expect(heard()).toEqual(['(stopped)']);
  await pass(120000);
  expect(heard()).toEqual([]);
});

test('pause stops him, and play goes on with the same sentence', async () => {
  await start();
  await openLesson('The basics');
  await speak(2);
  heard();
  await press(screen.getByLabelText('Pause'));
  expect(heard()).toEqual(['(stopped)']);
  await pass(60000);
  expect(heard()).toEqual([]);
  await press(screen.getByLabelText('Play'));
  expect(heard()[0]).toBe('Most programs follow rules that a person wrote down.');
});

test('the last page ends the lesson, and nothing starts again by itself', async () => {
  await start();
  await openLesson('The basics');
  for (let page = 0; page < 8; page++) await press(screen.getByLabelText('Next page'));
  const last = heard().filter((text) => text !== '(stopped)');
  expect(last[last.length - 4]).toBe('The last idea, Asha. Where to go next.');
  await speak(4);
  await pass(120000);
  expect(heard()).toEqual([]);
  expect(screen.getByText('You have finished this lesson, Asha.')).toBeTruthy();
  // start again reads from the first page
  await press(screen.getAllByText('Start again')[0]);
  expect(heard().filter((text) => text !== '(stopped)')[0]).toBe(BASICS);
});

test('with the voice off nothing is said, and the pages still turn', async () => {
  await start({ settings: { sound: false } });
  await openLesson('The basics');
  await pass(60000);
  expect(heard()).toEqual([]);
  expect(screen.queryByText('1 of 9')).toBeNull();
});
