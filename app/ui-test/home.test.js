// The home screen: pages side by side in place of one long page. Today, each level, later lessons, bookmarks.
import { screen } from '@testing-library/react-native';
import { LABS_DONE, LEARNER, back, cardOf, nameOf, pass, press, start } from './app';
import { wayFor } from '../path';

afterEach(() => { jest.useRealTimers(); });

const esc = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const tabs = () => screen.getAllByRole('tab').map(nameOf);
const chosen = () => nameOf(screen.getAllByRole('tab').find((t) => t.props['aria-selected'] || (t.props.accessibilityState || {}).selected));

test('today comes first, with the lesson that is up next, and one page holds the whole way as a path', async () => {
  await start({ settings: { sound: false } });
  const way = wayFor({ grade: 'none', part: 0 });
  expect(tabs()).toEqual(['Today', 'The network: all lessons, layer by layer']);
  expect(chosen()).toBe('Today');
  // the first lesson is on the page for today, and no level is
  expect(screen.getByLabelText(/^The basics\..*Up next\.$/)).toBeTruthy();
  expect(screen.queryByText('Layer 2: Pictures')).toBeNull();
  // the path: every level with its emblem line, and every lesson as a neuron that can be opened
  await press(screen.getByLabelText('The network: all lessons, layer by layer'));
  expect(chosen()).toBe('The network: all lessons, layer by layer');
  for (const level of way.levels) expect(screen.getByRole('header', { name: level.name })).toBeTruthy();
  // in three sections, named after the parts of a network
  for (const name of ['Input layer', 'Hidden layers', 'Output layer']) expect(screen.getByRole('header', { name })).toBeTruthy();
  for (const lesson of way.lessons) expect(screen.getByLabelText(new RegExp(`^${lesson.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\.`))).toBeTruthy();
  expect(screen.getAllByText(/^0 of \d+ done · 0 of \d+ stars$/).length).toBe(way.levels.length);
  expect(screen.getByText('Start')).toBeTruthy(); // on the lesson to begin with
  expect(screen.queryByText(/^Your progress/)).toBeNull();
});

test('the path shows what was reached: stars under a lesson, and the count of its level', async () => {
  const way = wayFor({ grade: 'none', part: 0 }), first = way.lessons.filter((l) => l.level === 0);
  await start({ settings: { sound: false, stars: 1 }, extra: { ...LABS_DONE, 'ai-tutor:progress': { basics: { right: 6, of: 6 }, [first[1].key]: { right: 3, of: 6 } }, 'ai-tutor:challenges': { best: { basics: { right: 5, of: 5 } }, days: {} } } });
  await press(screen.getByLabelText('The network: all lessons, layer by layer'));
  expect(screen.getByText(`2 of ${first.length} done · 4 of ${3 * first.length} stars`)).toBeTruthy();
  expect(screen.getByLabelText(/^The basics\..*Done, 3 of 3 stars, quiz 6 of 6\. Deep dive quiz 5 of 5\.( Labs passed: \d of \d\.)?$/)).toBeTruthy();
  // the third lesson is the one to go on with, and the one after it is locked
  expect(screen.getByLabelText(new RegExp(`^${esc(first[2].name)}\\..*Up next\\.( Labs passed: \\d of \\d\\.)?$`)).props.accessibilityState.disabled).toBe(false);
  expect(screen.getByLabelText(new RegExp(`^${esc(first[3].name)}\\..*Locked: needs 1 star in "${esc(first[2].name)}"\\.( Labs passed: \\d of \\d\\.)?$`)).props.accessibilityState.disabled).toBe(true);
});

test('the arrows at the bottom go a page on and a page back, and stop at the ends', async () => {
  await start({ settings: { sound: false }, extra: { 'ai-tutor:journey': { marks: [{ lesson: 'basics', idea: 1 }] } } });
  expect(screen.getByLabelText('The page before').props.disabled ?? screen.getByLabelText('The page before').props.accessibilityState?.disabled).toBeTruthy();
  await press(screen.getByLabelText('The next page'));
  expect(chosen()).toBe('The network: all lessons, layer by layer');
  await press(screen.getByLabelText('The next page'));
  expect(chosen()).toBe('Bookmarks');
  await press(screen.getByLabelText('The page before'));
  expect(chosen()).toBe('The network: all lessons, layer by layer');
  for (let i = 0; i < 5; i++) await press(screen.getByLabelText('The next page'));
  expect(chosen()).toBe('Bookmarks');
  // "All lessons" on the page for today leads to the path
  await press(screen.getByLabelText('Today'));
  await press(screen.getByText(/^The network: all lessons, layer by layer ›/));
  expect(chosen()).toBe('The network: all lessons, layer by layer');
});

test('the page is still there after a lesson was opened and left', async () => {
  await start({ settings: { sound: false } });
  await press(screen.getByLabelText('The network: all lessons, layer by layer'));
  await press(await cardOf(new RegExp(`^${wayFor({ grade: 'none' }).lessons.find((l) => l.level === 3).name}`)));
  await pass(600);
  await back();
  expect(chosen()).toBe('The network: all lessons, layer by layer');
});

test('a child has a page for the lessons for older learners, and bookmarks get a page once there are some', async () => {
  const way = wayFor({ grade: '2', part: 0 });
  await start({ learner: { ...LEARNER, grade: '2' }, settings: { sound: false } });
  expect(tabs()).toContain(`${way.later.length} more lessons, not on your way`);
  expect(tabs()).not.toContain('Bookmarks');
  await press(screen.getByLabelText('The network: all lessons, layer by layer'));
  expect(screen.queryByRole('header', { name: way.levels[5].name })).toBeNull(); // a level without a lesson for this class is not on the path
  await press(screen.getByLabelText(/more lessons, not on your way$/));
  expect(screen.getByText('For later')).toBeTruthy();
  for (const lesson of way.later) expect(screen.getByText(lesson.name)).toBeTruthy();
  await start({ settings: { sound: false }, extra: { 'ai-tutor:journey': { marks: [{ lesson: 'basics', idea: 1 }] } } });
  await press(screen.getByLabelText('Bookmarks'));
  expect(chosen()).toBe('Bookmarks');
  expect(screen.getAllByText(/The basics/).length).toBeGreaterThan(0);
});

test('a lesson whose quiz was taken stays done, also while it is read again or its quiz is taken again', async () => {
  const { back, openLesson, tab } = require('./app');
  await start({ settings: { sound: false }, extra: { ...LABS_DONE, 'ai-tutor:progress': { basics: { right: 6, of: 6 }, data: { right: 3, of: 6 } }, 'ai-tutor:journey': { heard: { basics: 9, data: 9 } } } });
  const label = async (name) => (await cardOf(name)).props.accessibilityLabel;
  // done with any finished quiz, and the best score is shown with it
  expect(await label('The basics')).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\.( Labs passed: \d of \d\.)?$/);
  expect(await label('Data and datasets')).toMatch(/Done, 1 of 3 stars, quiz 3 of 6\.( Labs passed: \d of \d\.)?$/);
  // read again up to its third sentence, and left
  await openLesson('The basics');
  await press(screen.getByLabelText('Next sentence'));
  await press(screen.getByLabelText('Next sentence'));
  await pass(500);
  await back();
  expect(await label('The basics')).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\.( Labs passed: \d of \d\.)? Reading it again: idea 1 of 10\.$/);
  expect(screen.queryByText('In progress')).toBeNull();
  // left in its quiz
  await openLesson('The basics');
  await tab('Quiz');
  await back();
  expect(await label('The basics')).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\.( Labs passed: \d of \d\.)? Taking the quiz again\.$/);
});

test('stars lock the way: what follows the first lesson without its stars cannot be opened', async () => {
  const way = wayFor({ grade: 'none', part: 0 }), second = way.lessons[1], third = way.lessons[2];
  const plain = (name) => name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const label = async (name) => (await cardOf(new RegExp(`^${plain(name)}\\.`))).props.accessibilityLabel;
  const disabled = async (name) => !!(await cardOf(new RegExp(`^${plain(name)}\\.`))).props.accessibilityState.disabled;
  // a new learner: only the first lesson is open
  await start({ settings: { sound: false, stars: 1 } });
  expect(await disabled('The basics')).toBe(false);
  expect(await label(second.name)).toMatch(/Locked: needs 1 star in "The basics"\.( Labs passed: \d of \d\.)?$/);
  expect(await disabled(second.name)).toBe(true);
  await press(await cardOf(new RegExp(`^${second.name}\\.`)));
  await pass(600);
  expect(screen.queryByLabelText('Back to lessons')).toBeNull(); // nothing opened
  // one star on the first opens the second, and the third waits for the second
  await start({ settings: { sound: false, stars: 1 }, extra: { ...LABS_DONE, 'ai-tutor:progress': { basics: { right: 3, of: 6 } } } });
  expect(await label('The basics')).toMatch(/Done, 1 of 3 stars, quiz 3 of 6\.( Labs passed: \d of \d\.)?$/);
  expect(await disabled(second.name)).toBe(false);
  expect(await label(third.name)).toMatch(new RegExp(`Locked: needs 1 star in "${second.name}"\\.( Labs passed: \\d of \\d\\.)?$`));
  // with two stars asked for, the same score is not enough, and the card says what is missing
  await start({ settings: { sound: false, stars: 2 }, extra: { ...LABS_DONE, 'ai-tutor:progress': { basics: { right: 3, of: 6 } } } });
  expect(await label('The basics')).toMatch(/\. 1 of 3 stars, quiz 3 of 6, needs 2 stars\.( Labs passed: \d of \d\.)?$/);
  expect(await disabled(second.name)).toBe(true);
  // a lesson taken before stays open, and shows its challenge score
  await start({ settings: { sound: false, stars: 3 }, extra: { ...LABS_DONE, 'ai-tutor:progress': { basics: { right: 3, of: 6 }, [third.key]: { right: 2, of: 6 } }, 'ai-tutor:challenges': { best: { basics: { right: 4, of: 5 } }, days: {} } } });
  expect(await disabled(third.name)).toBe(false);
  expect(await label('The basics')).toMatch(/Deep dive quiz 4 of 5\.( Labs passed: \d of \d\.)?$/);
  // "All open" in Settings takes the locks away
  await start({ settings: { sound: false, stars: 0 } });
  expect(await disabled(third.name)).toBe(false);
});

test('the section and layer at the top of the Network stay named in a bar while it is scrolled', async () => {
  const { fireEvent } = require('@testing-library/react-native');
  await start({ settings: { sound: false } });
  await press(screen.getByLabelText('The network: all lessons, layer by layer'));
  // before any scrolling: where the lesson to go on with is
  expect(screen.getByLabelText('You are in: Input layer, Start here')).toBeTruthy();
  // the layers lie below each other, a thousand apart
  for (let i = 0; i < 8; i++) await fireEvent(screen.getByTestId(`layer${i}`), 'layout', { nativeEvent: { layout: { x: 0, y: 1000 * i, width: 360, height: 1000 } } });
  const scrollTo = async (y) => { await fireEvent.scroll(screen.getByTestId('layer0'), { nativeEvent: { contentOffset: { x: 0, y }, contentSize: { height: 8000, width: 360 }, layoutMeasurement: { height: 600, width: 360 } } }); await pass(50); };
  await scrollTo(1500);
  expect(screen.getByLabelText('You are in: Input layer, Layer 1: First models')).toBeTruthy();
  await scrollTo(2900);
  expect(screen.getByLabelText('You are in: Input layer, Layer 2: Pictures')).toBeTruthy(); // still the old section
  await scrollTo(3000);
  expect(screen.getByLabelText('You are in: Hidden layers, Layer 3: Language')).toBeTruthy(); // the next section has arrived
  await scrollTo(7400);
  expect(screen.getByLabelText('You are in: Output layer, Layer 7: Real projects')).toBeTruthy();
  await scrollTo(0);
  expect(screen.getByLabelText('You are in: Input layer, Start here')).toBeTruthy();
  // the bar belongs to the Network only
  await press(screen.getByLabelText('Today'));
  expect(screen.queryByLabelText(/^You are in:/)).toBeNull();
});

test('the pages of the home screen have a picture on their tabs', async () => {
  await start({ settings: { sound: false }, extra: { 'ai-tutor:journey': { marks: [{ lesson: 'basics', idea: 1 }] } } });
  const pictures = (node) => (node.type === 'Image' ? 1 : 0) + (node.children || []).filter((child) => typeof child !== 'string').reduce((sum, child) => sum + pictures(child), 0);
  for (const name of ['Today', 'The network: all lessons, layer by layer', 'Bookmarks']) expect(pictures(screen.getByRole('tab', { name }))).toBe(1);
});

test('the ring around a lesson says how far the lesson, its quiz and its labs are', async () => {
  await start({ settings: { sound: false, stars: 1 }, extra: {
    'ai-tutor:reads': { done: {} },
    'ai-tutor:progress': { basics: { right: 6, of: 6 }, around: { right: 1, of: 6 } },
    'ai-tutor:labs': { best: { 'basics:0': { right: 10, of: 10 }, 'basics:1': { right: 8, of: 8 }, 'basics:2': { right: 6, of: 6 }, 'around:0': { right: 8, of: 8 } } },
    'ai-tutor:journey': { heard: { basics: 9, around: 9, rules: 4 } },
  } });
  await press(screen.getByRole('tab', { name: 'The network: all lessons, layer by layer' }));
  await pass(400);
  // the legend says what the parts are
  expect(screen.getByLabelText('The ring around a lesson shows what there is to do: the lesson, the training of its model, its quiz and its labs')).toBeTruthy();
  const rings = screen.getAllByTestId('ring', { includeHiddenElements: true }).map((ring) => ring.props.accessibilityLabel);
  // everything done, and it glows
  expect(rings[0]).toBe('lesson read, quiz done, labs done');
  expect(screen.getAllByTestId('ring-glow', { includeHiddenElements: true }).length).toBe(1);
  // read, the quiz taken without its star, one lab of three passed
  expect(rings[1]).toBe('lesson read, quiz under way, labs under way');
  // being read, nothing else yet
  expect(rings[2]).toBe('lesson being read, quiz not taken, labs not begun');
  // not begun
  expect(rings[3]).toBe('lesson not begun, quiz not taken, labs not begun');
  // the marks are lit as far as each part is done
  expect(screen.getAllByTestId('ring-lesson-lit', { includeHiddenElements: true }).length).toBe(8 + 8 + 6);
  expect(screen.getAllByTestId('ring-quiz-lit', { includeHiddenElements: true }).length).toBe(8 + 4);
});

test('with several profiles on a phone, the buttons at the top are pictures alone, so that the title keeps its room', async () => {
  const { Dimensions } = require('react-native'), { act } = require('@testing-library/react-native');
  const before = Dimensions.get('window');
  const at = (width, height) => act(async () => { Dimensions.set({ window: { ...before, width, height }, screen: { ...before, width, height } }); });
  const two = { 'ai-tutor:profiles': { active: 'first', list: ['first', 'p2'], before: null } };
  try {
    await at(360, 760);
    await start({ settings: { sound: false }, extra: two });
    // the words are gone, and the buttons still say what they are
    expect(screen.queryByText('Switch')).toBeNull();
    expect(screen.queryByText('Settings')).toBeNull();
    expect(screen.getByLabelText('Switch profile')).toBeTruthy();
    expect(screen.getByText('Easy Learn AI').props.numberOfLines).toBe(2);
    await press(screen.getByLabelText('Settings'));
    await pass(400);
    expect(screen.getByLabelText('Goals settings')).toBeTruthy();
    // one learner alone keeps the word, and so does a wide screen with several
    await start({ settings: { sound: false } });
    expect(screen.getByText('Settings')).toBeTruthy();
    await at(800, 1100);
    await start({ settings: { sound: false }, extra: two });
    expect(screen.getByText('Switch')).toBeTruthy();
    expect(screen.getByText('Settings')).toBeTruthy();
  } finally { await at(before.width, before.height); }
});
