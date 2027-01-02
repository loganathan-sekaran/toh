// The lab ("Your turn"), the themes, and models that train while you watch.
import { fireEvent, screen } from '@testing-library/react-native';
import { cardOf, nameOf, textOf, openLesson, pass, press, start, stored, tab, tapAll } from './app';
import { wayFor } from '../path';
import { create, starter } from '../core/lab';

afterEach(() => { jest.useRealTimers(); });
const way = wayFor({ grade: 'none', part: 0 });
const DONE = { 'ai-tutor:progress': Object.fromEntries(way.lessons.map((l) => [l.key, { right: 6, of: 6 }])) };

// A use case with its examples already in, as the "Use ..." button of the first step gives it.
const project = (kind) => ({ ...create(kind, 7), ...starter(kind), id: 7 });
const button = (name) => screen.queryAllByRole('button').find((b) => (name instanceof RegExp ? name.test(nameOf(b)) : nameOf(b) === name));

test.each([['sentences', 'Make your own sentence model'], ['pictures', 'Make your own picture model'], ['maze', 'Make your own maze']])('the lab: a use case with %s, through its seven steps to a trained model', async (kind, card) => {
  await start({ settings: { sound: false }, extra: { ...DONE, 'ai-tutor:lab': { projects: [project(kind)] } } });
  await pass(3000);
  await press(await cardOf(card));
  await pass(600);
  await press(button(new RegExp(`^${starter(kind).name}`)) || screen.getByText(starter(kind).name));
  await pass(600);
  expect(button('Back to the Lab')).toBeTruthy();
  for (let step = 1; step <= 6; step++) {
    await tapAll({ skip: /Delete|Back|^Step \d|Next ›|^‹|Done|Keep it|badge|certificate|Goal|rank|in a row|^Remove example/, most: 14 });
    if (step === 2 && kind !== 'maze') {
      const before = stored('lab').projects[0].examples.length;
      await press(button(/^Remove example/)); // one goes, and the rest is still enough
      expect(stored('lab').projects[0].examples.length).toBe(before - 1);
      for (const input of screen.queryAllByPlaceholderText(/./)) { await fireEvent.changeText(input, 'thank you so much'); const add = button(/^Add to "/); if (add) await press(add); }
    }
    await pass(step === 6 ? 20000 : 500); // a model that trains gets its time
    if (!button('Next ›')) throw new Error(`step ${step}: ` + screen.queryAllByRole('button').map(nameOf).join(' | ').slice(0, 400));
    await press(button('Next ›'));
  }
  expect(screen.getAllByText(/^Step \d of 7$/).map(textOf)).toEqual(['Step 7 of 7']);
  await tapAll({ skip: /Delete|Back|^Step \d|^‹|Done|badge|certificate|Goal|rank|in a row/, most: 10 });
  if (button('Done')) await press(button('Done'));
  await pass(400);
  expect(stored('lab').projects.length).toBe(1);
}, 240000);

test('the lab: a new use case starts empty, takes the ready-made examples, and can be deleted', async () => {
  await start({ settings: { sound: false }, extra: DONE });
  await pass(3000);
  await press(await cardOf('Make your own sentence model'));
  await pass(600);
  await press(button(/^Sentences/));
  await pass(600);
  expect(stored('lab').projects.length).toBe(1);
  await press(button(/^Use "/));
  expect(stored('lab').projects[0].examples.length).toBeGreaterThan(4);
  await press(screen.getByText('Delete this use case'));
  await press(screen.getByText('Yes, delete it'));
  await pass(400);
  expect(stored('lab').projects.length).toBe(0);
});

test('themes: each one can be chosen, and one of your own can be made and changed', async () => {
  await start({ settings: { sound: false } });
  await press(screen.getByText('Settings'));
  await press(screen.getByLabelText('Look settings'));
  await press(screen.getByText(/Choose another theme/));
  await pass(500);
  await press(screen.getByText('Ocean'));
  expect(stored('settings').look).toBe('ocean');
  await press(screen.getByText('Make my own from Ocean'));
  await pass(500);
  expect(stored('themes').own.length).toBe(1);
  expect(stored('settings').look).toBe(stored('themes').own[0].key);
  // the editor is in three parts, side by side: name and preview, colours, and the rest
  expect(screen.getByLabelText('Name of the theme')).toBeTruthy();
  expect(screen.queryByText('Make a copy')).toBeNull();
  await press(screen.getByRole('tab', { name: 'Colours of the theme' }));
  expect(screen.getByText(/^If a colour would be hard to read/)).toBeTruthy();
  expect(screen.queryByLabelText('Name of the theme')).toBeNull();
  await press(screen.getByRole('tab', { name: 'Copy, undo, delete' }));
  expect(screen.getByText('Make a copy')).toBeTruthy();
  await press(screen.getByRole('tab', { name: 'Name and preview' }));
  const pressed = await tapAll({ skip: /^‹|Back to/, most: 70 });
  expect(pressed.length).toBeGreaterThan(10);
  for (const input of screen.queryAllByDisplayValue(/./)) await fireEvent.changeText(input, '#336699');
  await pass(500);
}, 120000);

// One correction, which is shown in so many parts.
const correct = async (parts) => { for (let k = 0; k < parts; k++) await press(screen.getByLabelText('Next part')); };

test('a model trains while you watch, can be paused, and gives its scores', async () => {
  await start({ settings: { sound: false } });
  await openLesson('One neuron');
  await tab('Watch');
  await press(screen.getByText('Train'));
  await pass(20000);
  await press(screen.getByText(/Pause|Train more|Again,/));
  await press(screen.getByLabelText('Next part'));
  await tab('Scores');
  expect(screen.getByText('How is it doing?')).toBeTruthy();
  await tab('Design');
  await tapAll({ skip: /Back to lessons|^‹/, most: 30 });
  await pass(5000);
}, 120000);

test('the tower learns by trying: attempts, practice and study', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Tower of Hanoi');
  await tab('Watch');
  await press(screen.getByText('Play'));
  await pass(90000);
  for (const name of ['Inside', 'Scores', 'Tries', 'Design']) { await tab(name); await pass(2000); }
  await tapAll({ skip: /Back to lessons|^‹/, most: 30 });
}, 240000);

test('digits: training, the test with a picture of your own, and the scores', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Handwritten digits');
  await tab('Watch');
  await press(screen.getByText('Train'));
  await pass(15000);
  for (const name of ['Inside', 'Scores', 'Test', 'Design']) { await tab(name); await tapAll({ skip: /Back to lessons|^‹|^(Ideas|Watch|Inside|Scores|Test|Quiz|Design)$/, most: 14 }); await pass(1500); }
}, 240000);

test('chess: it plays itself, and you can play against it', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Chess');
  await tab('Watch');
  await press(screen.getByText('Let it play itself'));
  await pass(20000);
  await tab('Play');
  await tapAll({ skip: /Back to lessons|^‹|^(Ideas|Watch|Scores|Play|Quiz|Design)$/, most: 20 });
}, 240000);

test('from noise to picture: the slider goes back from the finished dots to the noise', async () => {
  await start({ settings: { sound: false } });
  await openLesson('From noise to picture');
  await tab('Watch');
  await correct(6);
  await pass(300);
  const slider = () => screen.getByLabelText('From noise to picture', { exact: true }), move = async (actionName) => { await fireEvent(slider(), 'accessibilityAction', { nativeEvent: { actionName } }); await pass(100); };
  expect(screen.getAllByLabelText('Real dots in blue, new dots in orange: finished')[0]).toBeTruthy();
  await move('decrement');
  expect(screen.getAllByLabelText('Real dots in blue, new dots in orange: turn 9 of 10')[0]).toBeTruthy();
  for (let k = 0; k < 9; k++) await move('decrement');
  expect(screen.getAllByLabelText('Real dots in blue, new dots in orange: only noise')[0]).toBeTruthy();
}, 120000);

test('deciding by questions: every step asks one more, and the questions can be read', async () => {
  await start({ settings: { sound: false } });
  await openLesson('Deciding by questions');
  await tab('Watch');
  expect(screen.getByText('Its questions')).toBeTruthy();
  await correct(4);
  await pass(300);
  expect(screen.getAllByText(/^Is it (left of|below) /).length).toBe(1);
  await correct(4);
  await pass(300);
  expect(screen.getAllByText(/Is it (left of|below) /).length).toBe(2);
}, 120000);
