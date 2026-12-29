// The lesson player: Pico reads only the lesson and the tab that is to be seen.
import { act, screen } from '@testing-library/react-native';
import { back, heard, openLesson, pass, press, speak, start, tab } from './app';

const BASICS = 'Let us begin, Asha. Why learn about AI?', DATA = 'Let us begin, Asha. Why data comes first.';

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
  expect(heard()[0]).toBe('What is AI?');
  expect(screen.getByText('2/10')).toBeTruthy();
});

test('he stops when the quiz is opened, and goes on from there when the ideas come back', async () => {
  await start();
  await openLesson('The basics');
  await speak(2); // the title and the first sentence are done
  heard();
  await tab('Quiz');
  const [stop, ...quiz] = heard();
  expect(stop).toBe('(stopped)');
  expect(quiz.every((t) => / A: /.test(t))).toBe(true); // only the first question of the quiz is read now
  // nothing more is said behind the quiz, however long it takes
  await pass(120000);
  expect(heard()).toEqual([]);
  await tab('Ideas');
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('In this lesson I show you what AI is and how a machine learns.'); // the question is cut off first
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
  expect(later[0]).toBe('What is data?');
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
  expect(heard()[0]).toBe('In this lesson I show you what AI is and how a machine learns.');
});

test('the last page ends the lesson, and nothing starts again by itself', async () => {
  await start();
  await openLesson('The basics');
  for (let page = 0; page < 9; page++) await press(screen.getByLabelText('Next page'));
  const last = heard().filter((text) => text !== '(stopped)');
  expect(last[last.length - 4]).toBe('The last idea. Where to go next.'); // the name is said at the beginning and at the end, not in between
  await speak(4);
  // what comes next is not offered at once: the last scene and its caption stay for a moment
  await pass(600);
  expect(screen.queryByText('You have finished this lesson, Asha.')).toBeNull();
  expect(screen.queryByLabelText('Say this sentence again')).toBeTruthy();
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
  expect(screen.queryByText('1 of 10')).toBeNull();
});

// He is in the middle of a sentence: the voice has begun it and has said the word at `letter`.
// Time passes as it would, or the word would come too early to be believed.
const into = async (letter) => { await act(async () => { global.voice.start(); }); await pass(80 * letter); await act(async () => { global.voice.word(letter); }); await pass(100); };

test('"sentence back" first begins the current sentence again, and only then goes to the one before', async () => {
  await start();
  await openLesson('The basics');
  await speak(2); // the title and the first sentence are done
  await into(30); // well into "Most programs follow rules that a person wrote down."
  heard();
  await press(screen.getByLabelText('Previous sentence'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('In this lesson I show you what AI is and how a machine learns.');
  // pressed again at its beginning, it goes to the sentence before
  await press(screen.getByLabelText('Previous sentence'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('Hello, I am Professor Pico.');
});

test('a tap on the caption says the sentence again, wherever he is in it', async () => {
  await start();
  await openLesson('The basics');
  await speak(2);
  await into(4);
  heard();
  await press(screen.getByLabelText('Say this sentence again'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('In this lesson I show you what AI is and how a machine learns.');
  await into(40);
  await press(screen.getByLabelText('Say this sentence again'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('In this lesson I show you what AI is and how a machine learns.');
  // and "next sentence" still goes on
  await press(screen.getByLabelText('Next sentence'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('AI already picks videos, translates and helps doctors.');
});

test('while he waits, "sentence back" also repeats the sentence he stopped in', async () => {
  await start();
  await openLesson('The basics');
  await speak(2);
  await into(30);
  await press(screen.getByLabelText('Pause'));
  heard();
  await press(screen.getByLabelText('Previous sentence'));
  await press(screen.getByLabelText('Play'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toBe('In this lesson I show you what AI is and how a machine learns.');
});
