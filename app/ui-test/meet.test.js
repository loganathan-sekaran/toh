// Before a model is trained for the first time, it is explained: see Meet.js and meet/.
import { fireEvent, screen } from '@testing-library/react-native';
import { LEARNER, back, openLesson, pass, press, start, stored, tab } from './app';
import { onward } from '../Meet';
import { MEET } from '../meet';
import { LESSONS } from '../path';

afterEach(() => { jest.useRealTimers(); });
const quiet = { settings: { sound: false }, meet: true };

test('one neuron: page after page, then the training begins by itself', async () => {
  await start(quiet);
  await openLesson('One neuron');
  await tab('Watch');
  expect(screen.queryByText('Train')).toBeNull(); // nothing to press before it is explained
  const { pages } = MEET.line;
  for (const [i, page] of pages.entries()) {
    expect(screen.getByRole('header', { name: page.name })).toBeTruthy();
    expect(screen.getByText(page.say)).toBeTruthy();
    if (i < pages.length - 1) await press(screen.getByLabelText(`Next: ${pages[i + 1].name}`));
  }
  await press(screen.getByLabelText('Back to the page before'));
  expect(screen.getByText(pages[pages.length - 2].say)).toBeTruthy();
  await press(screen.getByLabelText(`Page ${pages.length} of ${pages.length}: One round`));
  await press(screen.getByText('Start the training'));
  expect(stored('tries').kept.met).toEqual({ line: true });
  expect(screen.getByText('Pause')).toBeTruthy();
  await pass(200);
  expect(screen.getByText(/goes in\. Its size is/)).toBeTruthy(); // the first correction, part by part
  await pass(4500);
  expect(screen.getByText(/^Input times weight/)).toBeTruthy();
}, 60000);

test('it is shown once, can be skipped, and comes again when asked', async () => {
  await start(quiet);
  await openLesson('Decision boundaries');
  await tab('Watch');
  await press(screen.getByText('Skip to the training'));
  expect(screen.getByText('Pause')).toBeTruthy();
  await pass(1000);
  await press(screen.getByText('Explain this model again'));
  expect(screen.getByText(MEET.boundary.pages[0].say)).toBeTruthy();
  await press(screen.getByText('Back to the training'));
  expect(screen.queryByText('Pause')).toBeNull(); // it paused, and goes on when the learner says so
  expect(screen.getByText('Go on')).toBeTruthy();
  await back();
  await openLesson('Decision boundaries');
  await tab('Watch');
  expect(screen.queryByText('Skip to the training')).toBeNull();
}, 60000);

test('every model of the course shows all its pages', async () => {
  await start(quiet);
  for (const lesson of LESSONS.filter((l) => MEET[l.key])) {
    await openLesson(new RegExp(`^${lesson.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\.`));
    await tab('Watch');
    const { pages } = MEET[lesson.key];
    for (let i = 0; i < pages.length; i++) {
      await press(screen.getByLabelText(`Page ${i + 1} of ${pages.length}: ${pages[i].name}`));
      expect(screen.getByText(pages[i].say)).toBeTruthy();
      for (const [, means] of pages[i].words || []) expect(screen.getByText(new RegExp(means))).toBeTruthy();
      if (pages[i].name === 'Learning rate' && lesson.key !== 'maze') expect(screen.getByLabelText(/^Learning rate .*too large$/)).toBeTruthy();
    }
    await press(screen.getByText('Start the training'));
    expect(screen.getByText('Explain this model again')).toBeTruthy();
    await back();
    jest.clearAllMocks();
  }
}, 240000);

test('settings of one\'s own go straight to the training', async () => {
  for (const [name, button] of [['Three kinds of flower', 'Start with these'], ['Handwritten digits', 'Train from scratch'], ['Tower of Hanoi', 'Train again']]) {
    await start(quiet);
    await openLesson(name);
    await tab('Design');
    await press(screen.getByText(button));
    expect(screen.queryByText('Skip to the training')).toBeNull();
    expect(screen.getByText('Explain this model again')).toBeTruthy();
  }
}, 60000);

test('the younger classes keep their simple view', async () => {
  await start({ ...quiet, learner: { ...LEARNER, grade: '3', level: 'new' } });
  await openLesson('Guess the price');
  await tab('Watch');
  expect(screen.queryByText('Skip to the training')).toBeNull();
}, 60000);

test('a name that would be cut is left out of the button', () => {
  expect(onward('Input')).toBe('Next: Input ›');
  expect(onward('Backpropagation')).toBe('Backpropagation ›');
  expect(onward('How the error goes back')).toBe('Next ›');
});

test('on the narrowest phone nothing is cut: the count of the ideas, what Pico says, and the words about the learning rate', async () => {
  const { Dimensions, StyleSheet } = require('react-native'), { act } = require('@testing-library/react-native'), before = Dimensions.get('window');
  const at = (width, height) => act(async () => { Dimensions.set({ window: { ...before, width, height }, screen: { ...before, width, height } }); });
  await at(320, 568);
  await start({ settings: { sound: false }, meet: true });
  await openLesson('Three kinds of flower');
  const buttons = ['Show all the words', 'Captions'].map((label) => StyleSheet.flatten(screen.getByLabelText(label).props.style));
  for (const b of buttons) expect(b.minWidth + 2 * b.paddingHorizontal).toBeLessThanOrEqual(56);
  await tab('Watch');
  const { pages } = MEET.flowers, drawing = () => screen.queryByLabelText(/^A drawing of the model/);
  expect(drawing()).toBeTruthy();
  await press(screen.getByLabelText(`Page 10 of ${pages.length}: Learning rate`));
  expect(drawing()).toBeNull(); // the three valleys take its place
  await press(screen.getByText('Skip to the training'));
  await pass(1500);
  expect(screen.getByText(/It gets \d+ of the 50/).props.numberOfLines).toBe(5);
  await at(before.width, before.height);
}, 60000);
