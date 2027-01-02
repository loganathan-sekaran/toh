// Long titles are not cut off, and what the screens say of each other and of what is kept is true.
import { screen } from '@testing-library/react-native';
import { back, openLesson, press, start, tab, nameOf } from './app';
import { LABS } from '../labs';

afterEach(() => { jest.useRealTimers(); });
const flat = (style) => [style].flat(9).reduce((all, part) => ({ ...all, ...part }), {});

test('a long title gets two lines beside the counters, a short one stays large', async () => {
  await start();
  await openLesson('One neuron: house prices');
  const long = screen.getByRole('header', { name: 'One neuron: house prices' });
  expect(long.props.numberOfLines).toBe(2);
  expect(flat(long.props.style).fontSize).toBe(15);
  await back();
  await openLesson('The basics');
  expect(flat(screen.getByRole('header', { name: 'The basics' }).props.style).fontSize).toBe(18);
});

test('the name of a lab gets two lines, because the speaker stands beside it', async () => {
  await start();
  await openLesson('The basics');
  await tab('Lab');
  await press(screen.getByLabelText(new RegExp(`^Lab 1: ${LABS.basics.tasks[0].title}`)));
  expect(screen.getByText(new RegExp(`^Lab 1 of \\d: ${LABS.basics.tasks[0].title}$`)).props.numberOfLines).toBe(2);
});

test('after a quiz with a miss the learner is told where the missed questions come back, by its name on the home screen', async () => {
  await start();
  await openLesson('The basics');
  await tab('Quiz');
  const { PRACTICE } = require('../practice');
  const right = new Set(PRACTICE.basics.filter((q) => typeof q !== 'function').flatMap((q) => q.options.filter((o) => o.right).map((o) => o.text)));
  for (let n = 0; n < 12 && !screen.queryByText('Continue ›'); n++) {
    // always a wrong one, also when it is asked again
    const wrong = screen.getAllByRole('radio').find((choice) => ![...right].some((text) => { try { return !!require('@testing-library/react-native').within(choice).queryByText(text); } catch (e) { return false; } }));
    await press(wrong);
    await press(screen.getByText(/^Check answer/));
    await press(screen.getByText(/^(Next question|Try the .*missed.*|See my score)$/));
  }
  expect(screen.getByText(/I have noted what you missed for Fine-tuning, on the home screen\./)).toBeTruthy();
  expect(screen.queryByText(/Daily mix/)).toBeNull();
});

test('what is said about the name and the picture also tells of the backup', async () => {
  await start({ learner: null });
  expect(screen.getByText('Your name and picture stay on this device, unless you make a backup.')).toBeTruthy();
});

test('on its side, a lesson with seven parts has room for all of them, and one with three keeps its counters', async () => {
  const { Dimensions } = require('react-native'), { act } = require('@testing-library/react-native'), before = Dimensions.get('window');
  const at = (width, height) => act(async () => { Dimensions.set({ window: { ...before, width, height }, screen: { ...before, width, height } }); });
  await start();
  await openLesson('Handwritten digits');
  await tab('Scores');
  expect(screen.queryAllByTestId('counters').length).toBe(1);
  await at(844, 390);
  // the page of the scores has two sides of its own, which are no parts of the lesson
  expect(screen.getAllByRole('tab').map((t) => nameOf(t)).filter((name) => !['This training', 'My models'].includes(name)).length).toBe(7);
  expect(screen.queryAllByTestId('counters').length).toBe(0);
  await back();
  await openLesson('The basics');
  await tab('Lab');
  expect(screen.queryAllByTestId('counters').length).toBe(1);
  await at(before.width, before.height);
});
