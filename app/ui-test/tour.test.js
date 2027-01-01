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
// Whether a text is drawn behind the tour: the tour is in front of everything, so what is behind it is
// hidden from a screen reader, but it must not be folded away.
const flat = (style) => [style].flat(9).reduce((all, part) => ({ ...all, ...part }), {});
const behind = (text) => screen.queryAllByText(text, { includeHiddenElements: true }).some((node) => { for (let e = node; e; e = e.parent) if (e.props && e.props.style && flat(e.props.style).display === 'none') return false; return true; });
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
  await act(async () => { global.voice.start(); });
  await pass(150);
  expect(screen.getByTestId('tour-title-read')).toBeTruthy();
  await press(screen.getByLabelText('Mute the tour'));
  expect(heard()).toEqual(['(stopped)']);
  // and what was marked is no longer marked
  await pass(3000);
  expect(screen.queryByTestId('tour-title-read')).toBeNull();
  expect(screen.queryByTestId('tour-sentence')).toBeNull();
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
      // muted, nothing is marked: no title, no sentence and no word, however long it stays
      for (const wait of [400, 2500, 20000]) {
        await pass(wait);
        expect(screen.queryByTestId('tour-title-read')).toBeNull();
        expect(screen.queryByTestId('tour-word')).toBeNull();
        expect(screen.queryByTestId('tour-sentence')).toBeNull();
      }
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
    // for the read-aloud button the quiz of the lesson is shown, and for the rest its ideas
    if (GUIDE[k].where === 'lesson') expect(behind('Question 1 of 6')).toBe(GUIDE[k].tab === 'quiz');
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

test('with the voice on, the quiz behind the tour is not read aloud: only the tour speaks', async () => {
  await start({ learner: fresh, settings: { sound: true, effects: 'off' } });
  await press(screen.getByText('Start the tour'));
  const at = STEPS.length + GUIDE.findIndex((g) => g.spot === 'read-aloud');
  for (let k = 0; k < at; k++) await press(screen.getByText('Next ›'));
  heard();
  await pass(3000);
  expect(screen.getByText('Reading a quiz aloud')).toBeTruthy();
  expect(behind('Question 1 of 6')).toBe(true); // the quiz is in view behind it
  expect(screen.getByTestId('tour-ring')).toBeTruthy(); // and its speaker is lit
  const all = heard().filter((text) => text !== '(stopped)');
  expect(all.join(' ')).toBe(spoken(STOPS[at]));
  expect(all.some((text) => / A: /.test(text))).toBe(false);
  // after the tour the lesson is closed again
  await press(screen.getByLabelText('Skip the tour'));
  await pass(800);
  expect(behind('Question 1 of 6')).toBe(false);
});

// Goes through the welcome of a new profile up to its last page, where the first lesson is offered.
async function throughWelcome() {
  await press(screen.getByText('Go on without a name'));
  await press(screen.getByText('Go on in portrait'));
  await press(screen.getByText('I like it this way'));
  await press(screen.getByLabelText(/^Finished with studies\./));
  await press(screen.getByText('Go on'));
  await press(screen.getByText('I am new'));
  expect(screen.getByText('Start this lesson')).toBeTruthy();
}
async function addProfile() {
  await start({ settings: { sound: false } }); // somebody who knows the app already
  expect(screen.queryByText('Shall I show you around?')).toBeNull();
  await press(screen.getByText('Settings'));
  await pass(400);
  await press(screen.getByText('Add a profile')); // the row in Settings
  await pass(400);
  await press(screen.getAllByText('Add a profile').pop());
  await pass(1000);
  await throughWelcome();
}

test('a new profile gets the tour before its first lesson, and the lesson opens when the tour is over', async () => {
  await addProfile();
  heard();
  await press(screen.getByText('Start this lesson'));
  await pass(1500);
  // the tour asks first: the lesson is not open yet, and nothing of it is read
  expect(screen.getByText('Shall I show you around?')).toBeTruthy();
  expect(screen.queryByLabelText('Back to lessons', { includeHiddenElements: true })).toBeNull();
  expect(said()).toEqual([]);
  await press(screen.getByText('Start it muted'));
  for (let k = 0; k < STOPS.length - 1; k++) await press(screen.getByText('Next ›'));
  await pass(1000);
  await press(screen.getByText('Start learning'));
  await pass(1000);
  // now the lesson that was chosen is open on its steps, and begins when it is asked to
  expect(screen.queryByText(/^Tour: /)).toBeNull();
  expect(screen.getByLabelText('Back to lessons')).toBeTruthy();
  await press(screen.getByTestId('flow-lesson'));
  await pass(1000);
  expect(said().join(' ')).toMatch(/Why learn about AI\?/);
});

test('a new profile that skips the tour, at the question or inside its lesson, goes on to the lesson it chose', async () => {
  await addProfile();
  await press(screen.getByText('Start this lesson'));
  await pass(1500);
  await press(screen.getByLabelText('Skip the tour'));
  await pass(1000);
  expect(screen.getByLabelText('Back to lessons')).toBeTruthy();
  // skipped while the tour has a lesson open for its controls
  await addProfile();
  await press(screen.getByText('Start this lesson'));
  await pass(1500);
  await press(screen.getByText('Start it muted'));
  for (let k = 0; k < STEPS.length + GUIDE.findIndex((g) => g.where === 'lesson') + 1; k++) await press(screen.getByText('Next ›'));
  await pass(1000);
  await press(screen.getByLabelText('Skip the tour'));
  await pass(1000);
  expect(screen.getByLabelText('Back to lessons')).toBeTruthy();
  // the tour does not come again after it
  await press(screen.getByLabelText('Back to lessons'));
  await pass(1000);
  expect(screen.queryByText('Shall I show you around?')).toBeNull();
});

test('a new profile that wants to see all lessons first gets the tour on the home screen, and no lesson after it', async () => {
  await addProfile();
  await press(screen.getByText('See all lessons first'));
  await pass(1500);
  await press(screen.getByLabelText('Skip the tour'));
  await pass(1000);
  expect(screen.queryByLabelText('Back to lessons')).toBeNull();
  expect(screen.getByText('Settings')).toBeTruthy();
});
