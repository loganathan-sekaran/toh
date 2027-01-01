// Every page of a lesson can be read aloud: the explanation of a model, its training, and all the other parts.
import { screen } from '@testing-library/react-native';
import { LABS_DONE, LEARNER, heard, openLesson, pass, press, start, stored, tab } from './app';
import { MEET } from '../meet';
import { LABS } from '../labs';
import { DESIGN_NOTES } from '../design-notes';
import { meetWords } from '../core/pageWords';

afterEach(() => { jest.useRealTimers(); });
const words = () => heard().filter((t) => t !== '(stopped)');
const READ = 'Read this page aloud', STOP = 'Reading aloud. Stop';
// Presses the speaker of the page that is shown, and gives what he reads. Pressed again, he stops.
async function listen() {
  heard();
  await press(screen.getByLabelText(READ));
  const [text] = words();
  await press(screen.getByLabelText(STOP));
  expect(heard()).toEqual(['(stopped)']);
  expect(screen.getByLabelText(READ)).toBeTruthy();
  return text;
}

test('the explanation of a model is read page by page, and stopping him keeps the next pages silent', async () => {
  await start({ settings: { sound: true }, meet: true });
  await openLesson('One neuron'); heard();
  await tab('Watch');
  const { pages } = MEET.line;
  expect(words()).toEqual([meetWords(pages[0])]);
  await press(screen.getByLabelText(`Next: ${pages[1].name}`));
  expect(words()).toEqual([meetWords(pages[1])]);
  await press(screen.getByTestId('read-speaking'));
  heard();
  await press(screen.getByLabelText(`Next: ${pages[2].name}`)); await pass(500);
  expect(words()).toEqual([]);
  expect(stored('settings').readQuiz).toBe(false);
});

test('with the voice off, a page of the explanation is read when asked', async () => {
  await start({ settings: { sound: false }, meet: true });
  await openLesson('One neuron'); await tab('Watch'); heard();
  await press(screen.getByLabelText('Read aloud'));
  expect(words()).toEqual([meetWords(MEET.line.pages[0])]);
  // the next page: he does not go on with the words of the one before
  await press(screen.getByLabelText(`Next: ${MEET.line.pages[1].name}`));
  expect(heard()).toEqual(['(stopped)']);
});

test('the training: he reads what is happening, the training waits, and quizzes are still read', async () => {
  await start({ settings: { sound: false } });
  await openLesson('One neuron'); await tab('Watch');
  await press(screen.getByText('Train')); await pass(300);
  expect(screen.getByText('Pause')).toBeTruthy();
  const text = await listen();
  expect(text).toMatch(/goes in\. Its size is .+ Each dot is a house that was sold/);
  expect(screen.getByText('Go on')).toBeTruthy(); // it paused, so that the words fit the picture
  expect(stored('settings').readQuiz ?? null).toBeNull();
  // leaving the page stops him
  await press(screen.getByLabelText(READ)); heard();
  await tab('Scores');
  expect(heard()).toContain('(stopped)');
});

test('the next part of a correction is read by itself when the voice is on, and not when it is off', async () => {
  await start({ settings: { sound: true } });
  await openLesson('One neuron'); await tab('Watch'); heard();
  await press(screen.getByText('Next part ›'));
  expect(words()).toEqual([expect.stringMatching(/goes in\. Its size is/)]);
  await press(screen.getByText('Next part ›'));
  expect(words()).toEqual([expect.stringMatching(/^Input times weight/)]);
  await start({ settings: { sound: false } });
  await openLesson('One neuron'); await tab('Watch'); heard();
  await press(screen.getByText('Next part ›'));
  expect(words()).toEqual([]);
});

test('scores, trying it out, settings and reasons of a trained lesson', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Happy or sad');
  await tab('Scores');
  expect(await listen()).toMatch(/^How is it doing\? After 0 .+%/);
  await tab('Test');
  expect(await listen()).toBe('Write your own. Train it first. No word has a weight yet.');
  await tab('Design');
  expect(await listen()).toMatch(/^Can you do better\? .+ Change how it learns\. /);
  await press(screen.getByText('Why this design'));
  expect(await listen()).toMatch(/ Decision: /);
});

test('a puzzle: every one of its parts', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Tower of Hanoi');
  await tab('Watch');
  expect(await listen()).toMatch(/^Trying 1 disc from the start.+The model is playing alone/);
  await tab('Inside'); expect(await listen()).toMatch(/^Inside the network\. It reads the discs/);
  await tab('Scores'); expect(await listen()).toMatch(/^How is it doing\? After 0 attempts .+Sizes mastered: 0 of 8/);
  await tab('Tries'); expect(await listen()).toMatch(/^Every attempt so far\. .+Is it a rule or a memory\?/);
  await tab('Design'); expect(await listen()).toMatch(/^Can you do better\? .+The model: .+Learning rate: /);
  await press(screen.getByText('Why this design'));
  expect(await listen()).toContain(DESIGN_NOTES.hanoi[0].question);
  await tab('Watch'); heard();
  await press(screen.getByText('Step'));
  expect(words()).toEqual([]);
});

test('the digits: every one of their parts', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Handwritten digits');
  await tab('Watch'); expect(await listen()).toMatch(/Each correction uses \d+ training pictures/);
  await press(screen.getByText('Next part ›'));
  await tab('Inside'); expect(await listen()).toMatch(/^Inside the network\. Its \d+ filters/);
  await tab('Scores'); expect(await listen()).toMatch(/Accuracy on unseen pictures: .+Error \(loss\) over time: /);
  await tab('Test'); expect(await listen()).toMatch(/^Test it yourself\. .+Or draw your own\./);
  await tab('Design'); expect(await listen()).toMatch(/Pictures to learn from: .+Moved copies: off/);
});

test('chess: who to play against, and how the game stands', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Chess'); await tab('Play');
  expect(await listen()).toMatch(/^.*Who do you want to play against, Asha\? .+After 1,000 games/);
  await press(screen.getByText('I play white'));
  expect(await listen()).toMatch(/Tap a piece\./);
});

test('the menu of a lesson, the list of its labs, the score of a quiz and what comes next', async () => {
  await start({ settings: { sound: false }, extra: LABS_DONE });
  await openLesson('The basics', 'keep');
  expect(await listen()).toMatch(/^What would you like to do\? .+Take the quiz/);
  await tab('Lab');
  const text = await listen();
  expect(text).toContain(LABS.basics.title); expect(text).toMatch(/Lab 1: .+Best accuracy 100%/);
  await tab('Quiz');
  for (let i = 0; i < 12 && !screen.queryByText('Continue ›'); i++) {
    await press(screen.getAllByRole('radio')[0]);
    await press(screen.getByText(/^Check answer/));
    await press(screen.getByText(/^Next question$|^See my score$|^Try the/));
  }
  await pass(3000);
  expect(await listen()).toMatch(/^(All correct|\d of 6 correct)\. /);
  await press(screen.getByText('Continue ›'));
  expect(await listen()).toMatch(/^What comes next\. .+Take the lesson again/);
});

test('the younger classes can have the training read to them', async () => {
  await start({ settings: { sound: false }, learner: { ...LEARNER, grade: '3', level: 'new' } });
  await openLesson('Guess the price'); await tab('Watch');
  expect(await listen()).toMatch(/Ready\? Press the big button and watch it learn\.$/);
});
