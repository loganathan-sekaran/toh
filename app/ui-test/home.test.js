// The home screen: pages side by side in place of one long page. Today, each level, later lessons, bookmarks.
import { screen } from '@testing-library/react-native';
import { LEARNER, back, cardOf, nameOf, pass, press, start } from './app';
import { wayFor } from '../path';

afterEach(() => { jest.useRealTimers(); });

const tabs = () => screen.getAllByRole('tab').map(nameOf);
const chosen = () => nameOf(screen.getAllByRole('tab').find((t) => t.props['aria-selected'] || (t.props.accessibilityState || {}).selected));

test('today comes first, with the lesson that is up next, and each level has a page of its own', async () => {
  await start({ settings: { sound: false } });
  const way = wayFor({ grade: 'none', part: 0 });
  expect(tabs()).toEqual(['Today', ...way.levels.map((l) => l.name)]);
  expect(chosen()).toBe('Today');
  // the first lesson is on the page for today, and nothing of a later level is
  expect(screen.getByLabelText(/^The basics\..*Up next\.$/)).toBeTruthy();
  expect(screen.queryByText('Level 2: Pictures')).toBeNull();
  // a tab shows its level with all of its lessons, and only those
  await press(screen.getByLabelText('Level 2: Pictures'));
  expect(chosen()).toBe('Level 2: Pictures');
  for (const lesson of way.lessons) expect(!!screen.queryByText(lesson.name)).toBe(lesson.level === 2);
  expect(screen.queryByText(/^Your progress/)).toBeNull();
});

test('the arrows at the bottom go a page on and a page back, and stop at the ends', async () => {
  await start({ settings: { sound: false } });
  expect(screen.getByLabelText('The page before').props.disabled ?? screen.getByLabelText('The page before').props.accessibilityState?.disabled).toBeTruthy();
  await press(screen.getByLabelText('The next page'));
  expect(chosen()).toBe('Start here');
  await press(screen.getByLabelText('The next page'));
  expect(chosen()).toBe('Level 1: First models');
  await press(screen.getByLabelText('The page before'));
  expect(chosen()).toBe('Start here');
  for (let i = 0; i < 12; i++) await press(screen.getByLabelText('The next page'));
  expect(chosen()).toBe('Level 7: Real projects');
  // "All lessons" on the page for today leads to the first level
  await press(screen.getByLabelText('Today'));
  await press(screen.getByText(/^All lessons, level by level/));
  expect(chosen()).toBe('Start here');
});

test('the page is still there after a lesson was opened and left', async () => {
  await start({ settings: { sound: false } });
  await press(screen.getByLabelText('Level 3: Language'));
  await press(await cardOf(new RegExp(`^${wayFor({ grade: 'none' }).lessons.find((l) => l.level === 3).name}`)));
  await pass(600);
  await back();
  expect(chosen()).toBe('Level 3: Language');
});

test('a child has a page for the lessons of higher classes, and bookmarks get a page once there are some', async () => {
  const way = wayFor({ grade: '3', part: 0 });
  await start({ learner: { ...LEARNER, grade: '3' }, settings: { sound: false } });
  expect(tabs()).toContain(`${way.later.length} lessons for higher classes`);
  expect(tabs()).not.toContain('Bookmarks');
  expect(tabs()).not.toContain(way.levels[5].name); // a level without a lesson for this class has no page
  await press(screen.getByLabelText(/lessons for higher classes$/));
  expect(screen.getByText('For higher classes')).toBeTruthy();
  for (const lesson of way.later) expect(screen.getByText(lesson.name)).toBeTruthy();
  await start({ settings: { sound: false }, extra: { 'ai-tutor:journey': { marks: [{ lesson: 'basics', idea: 1 }] } } });
  await press(screen.getByLabelText('Bookmarks'));
  expect(chosen()).toBe('Bookmarks');
  expect(screen.getAllByText(/The basics/).length).toBeGreaterThan(0);
});

test('a lesson whose quiz was taken stays done, also while it is read again or its quiz is taken again', async () => {
  const { back, openLesson, tab } = require('./app');
  await start({ settings: { sound: false }, extra: { 'ai-tutor:progress': { basics: { right: 6, of: 6 }, data: { right: 3, of: 6 } }, 'ai-tutor:journey': { heard: { basics: 9, data: 9 } } } });
  const label = async (name) => (await cardOf(name)).props.accessibilityLabel;
  // done with any finished quiz, and the best score is shown with it
  expect(await label('The basics')).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\.$/);
  expect(await label('Data and datasets')).toMatch(/Done, 1 of 3 stars, quiz 3 of 6\.$/);
  // read again up to its third sentence, and left
  await openLesson('The basics');
  await press(screen.getByLabelText('Next sentence'));
  await press(screen.getByLabelText('Next sentence'));
  await pass(500);
  await back();
  expect(await label('The basics')).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\. Reading it again: idea 1 of 9\.$/);
  expect(screen.queryByText('In progress')).toBeNull();
  // left in its quiz
  await openLesson('The basics');
  await tab('Quiz');
  await back();
  expect(await label('The basics')).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\. Taking the quiz again\.$/);
});

test('stars lock the way: what follows the first lesson without its stars cannot be opened', async () => {
  const way = wayFor({ grade: 'none', part: 0 }), second = way.lessons[1], third = way.lessons[2];
  const label = async (name) => (await cardOf(new RegExp(`^${name}\\.`))).props.accessibilityLabel;
  const disabled = async (name) => !!(await cardOf(new RegExp(`^${name}\\.`))).props.accessibilityState.disabled;
  // a new learner: only the first lesson is open
  await start({ settings: { sound: false, stars: 1 } });
  expect(await disabled('The basics')).toBe(false);
  expect(await label(second.name)).toMatch(/Locked: needs 1 star in "The basics"\.$/);
  expect(await disabled(second.name)).toBe(true);
  await press(await cardOf(new RegExp(`^${second.name}\\.`)));
  await pass(600);
  expect(screen.queryByLabelText('Back to lessons')).toBeNull(); // nothing opened
  // one star on the first opens the second, and the third waits for the second
  await start({ settings: { sound: false, stars: 1 }, extra: { 'ai-tutor:progress': { basics: { right: 3, of: 6 } } } });
  expect(await label('The basics')).toMatch(/Done, 1 of 3 stars, quiz 3 of 6\.$/);
  expect(await disabled(second.name)).toBe(false);
  expect(await label(third.name)).toMatch(new RegExp(`Locked: needs 1 star in "${second.name}"\\.$`));
  // with two stars asked for, the same score is not enough, and the card says what is missing
  await start({ settings: { sound: false, stars: 2 }, extra: { 'ai-tutor:progress': { basics: { right: 3, of: 6 } } } });
  expect(await label('The basics')).toMatch(/\. 1 of 3 stars, quiz 3 of 6, needs 2 stars\.$/);
  expect(await disabled(second.name)).toBe(true);
  // a lesson taken before stays open, and shows its challenge score
  await start({ settings: { sound: false, stars: 3 }, extra: { 'ai-tutor:progress': { basics: { right: 3, of: 6 }, [third.key]: { right: 2, of: 6 } }, 'ai-tutor:challenges': { best: { basics: { right: 4, of: 5 } }, days: {} } } });
  expect(await disabled(third.name)).toBe(false);
  expect(await label('The basics')).toMatch(/Challenge quiz 4 of 5\.$/);
  // "All open" in Settings takes the locks away
  await start({ settings: { sound: false, stars: 0 } });
  expect(await disabled(third.name)).toBe(false);
});
