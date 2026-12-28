// The tour: it asks first, reads each stop aloud unless it is muted, shows the controls where they
// stand, can be skipped at every stop, and can be taken again from Settings.
import { act, screen } from '@testing-library/react-native';
import { LEARNER, heard, pass, press, start, stored, textOf } from './app';
import { GUIDE, STEPS, STOPS, spoken } from '../core/tour';

// Where the controls stand is told by the phone. Here every control that is known stands in one place,
// and one of them is not on the screen at all.
jest.mock('../spots', () => {
  const real = jest.requireActual('../spots');
  return { ...real, measure: async (name) => (name === 'tour' ? { x: 0, y: 24, width: 390, height: 800 } : name === 'progress' ? null : real.known(name) ? { x: 20, y: name.startsWith('lesson-tabs') ? 760 : 124, width: 200, height: 44 } : null) };
});

beforeAll(() => { global.tour = 'keep'; });
afterAll(() => { global.tour = undefined; });
afterEach(() => { jest.useRealTimers(); });

const fresh = { ...LEARNER, toured: false };
// What the voice was given, put together: it is handed over sentence by sentence.
const said = () => { const all = heard().filter((text) => text !== '(stopped)'); return all.length ? [all.join(' ')] : []; };

test('the tour asks before it begins, and then reads each page aloud', async () => {
  await start({ learner: fresh, settings: { sound: true, effects: 'off' } });
  heard();
  expect(screen.getByText('Shall I show you around?')).toBeTruthy();
  expect(screen.queryByText(/^Tour: /)).toBeNull();
  // it waits for an answer and says nothing meanwhile
  await pass(60000);
  expect(screen.getByText('Shall I show you around?')).toBeTruthy();
  expect(said()).toEqual([]);
  await press(screen.getByText('Start the tour'));
  await pass(400);
  expect(screen.getByText(`Tour: 1 of ${STOPS.length}`)).toBeTruthy();
  expect(screen.getByText(STEPS[0].title)).toBeTruthy();
  expect(said()).toEqual([spoken(STOPS[0])]);
  expect(screen.queryByText('‹ Back')).toBeNull();
  // as in a lesson, what is being read is marked: first the title
  expect(screen.queryByTestId('tour-title-read')).toBeNull();
  await act(async () => { global.voice.start(); });
  await pass(150);
  expect(textOf(screen.getByTestId('tour-title-read'))).toBe(STOPS[0].title);
  expect(screen.queryByTestId('tour-word')).toBeNull();
  // then the first sentence of the text, and in it the word that is being said
  await act(async () => { global.voice.finish(); });
  await act(async () => { global.voice.start(); global.voice.word(0); });
  await pass(150);
  expect(screen.queryByTestId('tour-title-read')).toBeNull();
  expect(textOf(screen.getByTestId('tour-word'))).toBe('I');
  expect(`I${textOf(screen.getByTestId('tour-sentence'))}`).toBe(STOPS[0].text.split('. ')[0] + '.');
  await act(async () => { global.voice.word(5); });
  await pass(150);
  expect(textOf(screen.getByTestId('tour-word'))).toBe('your');
  // when everything has been said, the marks go
  for (let k = 0; k < 6; k++) await act(async () => { global.voice.finish(); });
  await pass(150);
  expect(screen.queryByTestId('tour-word')).toBeNull();
  expect(screen.queryByTestId('tour-sentence')).toBeNull();
  await press(screen.getByText('Next ›'));
  await pass(400);
  expect(said()).toEqual([spoken(STOPS[1])]);
  // muting the tour stops the voice, and the next pages are silent
  await press(screen.getByLabelText('Mute the tour'));
  expect(heard()).toEqual(['(stopped)']);
  await press(screen.getByText('Next ›'));
  await pass(400);
  expect(said()).toEqual([]);
  expect(screen.getByText(STEPS[2].title)).toBeTruthy();
  // and turning it on again reads the page that is shown
  await press(screen.getByLabelText('The tour is muted. Read it aloud'));
  await pass(400);
  expect(said()).toEqual([spoken(STOPS[2])]);
  await press(screen.getByText('‹ Back'));
  expect(screen.getByText(STEPS[1].title)).toBeTruthy();
  expect(stored('settings').sound).toBe(true); // muting the tour changes nothing about the app
});

test('"Start it muted" goes through the whole tour without a word: pages, controls lit up on the home screen and in a lesson, and the end', async () => {
  await start({ learner: fresh, settings: { sound: true, effects: 'off' } });
  heard();
  await press(screen.getByText('Start it muted'));
  for (let k = 0; k < STEPS.length; k++) {
    expect(screen.getByText(STEPS[k].title)).toBeTruthy();
    expect(screen.getByText(STEPS[k].text)).toBeTruthy();
    // every page has a scene for what is said, as a lesson has
    expect(screen.getByTestId('tour-scene')).toBeTruthy();
    if (k === 0) {
      // in silence the page is gone through all the same: the title first, then sentence by sentence
      await pass(400);
      expect(screen.getByTestId('tour-title-read')).toBeTruthy();
      await pass(2500);
      expect(screen.queryByTestId('tour-title-read')).toBeNull();
      expect(STEPS[0].text).toContain(textOf(screen.getByTestId('tour-word')));
      for (const part of screen.getAllByTestId('tour-sentence')) expect(STEPS[0].text).toContain(textOf(part));
      // and when its time is over the marks go
      await pass(60000);
      expect(screen.queryByTestId('tour-word')).toBeNull();
      expect(screen.queryByTestId('tour-sentence')).toBeNull();
    }
    await press(screen.getByText('Next ›'));
  }
  for (let k = 0; k < GUIDE.length; k++) {
    await pass(1000);
    expect(screen.getByText(`Tour: ${STEPS.length + k + 1} of ${STOPS.length}`)).toBeTruthy();
    expect(screen.getByText(GUIDE[k].title)).toBeTruthy();
    expect(screen.getByText(GUIDE[k].text)).toBeTruthy();
    if (GUIDE[k].spot === 'progress') {
      // a control that is not on the screen: everything is dimmed and the words stand in the middle
      expect(screen.queryByTestId('tour-ring')).toBeNull();
      expect(screen.getByTestId('tour-dim')).toBeTruthy();
      expect(screen.getByTestId('tour-caption-middle')).toBeTruthy();
    } else {
      expect(screen.getByTestId('tour-ring')).toBeTruthy();
      expect(screen.getByTestId(GUIDE[k].spot === 'lesson-tabs' ? 'tour-caption-above' : 'tour-caption-below')).toBeTruthy();
    }
    // the lesson behind the tour does not begin to read
    expect(said()).toEqual([]);
    await press(screen.getByText('Next ›'));
  }
  await pass(1000);
  expect(screen.getByText('You are ready')).toBeTruthy();
  expect(screen.queryByLabelText('Skip the tour')).toBeNull();
  expect(stored('learner').toured).toBe(false);
  await press(screen.getByText('Start learning'));
  await pass(800);
  expect(screen.queryByText(/^Tour: /)).toBeNull();
  expect(stored('learner').toured).toBe(true);
  // the lesson that was opened for the controls is closed again, and nothing of it counts as heard
  expect(screen.queryByLabelText('Back to lessons')).toBeNull();
  expect(said()).toEqual([]);
  expect((stored('journey') || {}).heard || {}).toEqual({});
  // and it does not come again when the app is opened once more
  await start({ again: true });
  expect(screen.queryByText('Shall I show you around?')).toBeNull();
});

test('the tour can be skipped at the question and at a control, and Settings offers it again', async () => {
  await start({ learner: fresh, settings: { sound: false } });
  await press(screen.getAllByText('Skip the tour').pop());
  expect(screen.queryByText('Shall I show you around?')).toBeNull();
  expect(stored('learner').toured).toBe(true);
  await press(screen.getByText('Settings'));
  await pass(400);
  await press(screen.getByText('Take the tour'));
  await pass(400);
  expect(screen.getByText('Shall I show you around?')).toBeTruthy();
  await press(screen.getByText('Start the tour')); // asked for with its voice, so it reads, whatever the lessons do
  expect(screen.getByLabelText('Mute the tour')).toBeTruthy();
  for (let k = 0; k < STEPS.length + 7; k++) await press(screen.getByText('Next ›'));
  await pass(1000);
  expect(screen.getByText(GUIDE[7].title)).toBeTruthy(); // in the lesson
  await press(screen.getByLabelText('Skip the tour'));
  await pass(800);
  expect(screen.queryByText(/^Tour: /)).toBeNull();
  expect(screen.queryByLabelText('Back to lessons')).toBeNull(); // back on the home screen
});

test('the tour waits while a new learner is still being asked who they are', async () => {
  await start({ learner: null });
  expect(screen.queryByText('Shall I show you around?')).toBeNull();
});
