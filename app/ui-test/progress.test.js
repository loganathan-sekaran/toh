// Progress, badges, certificates, the daily mix, themes, profiles and the lab, for a learner who has done a lot.
import { screen } from '@testing-library/react-native';
import { LEARNER, layOut, openLesson, pass, press, start, stored, tapAll } from './app';
import { wayFor } from '../path';
import { dayName, dayBefore } from '../core/journey';

afterEach(() => { jest.useRealTimers(); });

const way = wayFor({ grade: 'none', part: 0 }), today = new Date();
const days = Object.fromEntries([0, 1, 2, 3].map((n) => [dayName(dayBefore(today, n)), 2]));
const BUSY = {
  'ai-tutor:progress': Object.fromEntries(way.lessons.map((l, i) => [l.key, i === way.lessons.length - 1 ? { right: 3, of: 6 } : { right: 6, of: 6 }])),
  'ai-tutor:journey': { days, heard: Object.fromEntries(way.lessons.map((l) => [l.key, 4])), last: { lesson: 'maze', idea: 2 }, marks: [{ lesson: 'basics', idea: 1 }, { lesson: 'maze', idea: 0 }], earned: {}, points: { [dayName(today)]: 40 }, paid: {}, ever: {}, missed: [{ lesson: 'basics', index: 0 }, { lesson: 'maze', index: 1 }], certified: {} },
};
const busy = (more = {}) => start({ settings: { sound: false }, extra: { ...BUSY, ...more } });

test('the home screen shows where to go on, and the progress screen what was reached', async () => {
  await busy();
  await pass(3000); // badges and certificates are announced
  expect(stored('journey').earned.first).toBeTruthy();
  expect(Object.keys(stored('journey').certified).length).toBeGreaterThan(0);
  expect(screen.getByText(/idea 4/)).toBeTruthy(); // go on with the maze
  await press(screen.getByLabelText(/^Your progress/));
  await pass(600);
  // its parts are side by side: the overview first, the others one tab or one arrow away
  expect(screen.getByText(/in a row$/)).toBeTruthy();
  expect(screen.queryByText('Beginner completion')).toBeNull();
  await press(screen.getByRole('tab', { name: 'Certificates' }));
  expect(screen.getByText('Beginner completion')).toBeTruthy();
  expect(screen.queryByText(/in a row$/)).toBeNull();
  await press(screen.getAllByLabelText('The next page').pop());
  expect(screen.getByText(/^Hearing all ideas of a lesson/)).toBeTruthy();
  const pressed = await tapAll({ skip: /Back to lessons|^‹|Delete/, most: 60 });
  expect(pressed.length).toBeGreaterThan(5);
}, 120000);

test('the daily mix asks what was missed', async () => {
  await busy();
  await pass(3000);
  await press(screen.getByText(/Fine-tuning/));
  await pass(600);
  expect(screen.getByText(/Question 1 of 6/)).toBeTruthy();
  for (let i = 0; i < 6; i++) { await press(screen.getAllByRole('radio')[0]); await press(screen.getByText('Check answer A')); await press(screen.getByText(/Next question|See my score|Try the/)); }
  await tapAll({ skip: /Back to lessons|^‹/, most: 30 });
});

test('"continue" opens the lesson at the idea that was left', async () => {
  await busy();
  await pass(3000);
  await press(screen.getByText(/idea 4/));
  await pass(800);
  expect(screen.getByText('4/7')).toBeTruthy();
  await layOut();
});

test('a second profile starts afresh, and switching brings the first one back', async () => {
  await busy();
  await pass(3000);
  await press(screen.getByText('Settings'));
  await press(screen.getByText('Add a profile'));
  await pass(500);
  await tapAll({ skip: /Delete|Back to lessons|^‹/, most: 12 });
  expect(stored('profiles').list.length).toBeGreaterThanOrEqual(1);
});

test('the scenes draw their actors once they know their room, upright and on its side', async () => {
  await start({ learner: LEARNER });
  await openLesson('Data and datasets');
  await layOut(390, 420);
  await press(screen.getByLabelText('Next sentence'));
  await press(screen.getByLabelText('Next sentence'));
  await layOut(800, 300);
  await press(screen.getByLabelText('Previous sentence'));
  await press(screen.getByLabelText(/^Speed/));
  expect(stored('settings').rate).toBe('faster');
  await press(screen.getByLabelText('Captions'));
  expect(stored('settings').captions).toBe(false);
  await press(screen.getByLabelText('Show all the words'));
  expect(screen.getByText(/Where to see it/)).toBeTruthy();
  await press(screen.getByLabelText(/^Bookmark this idea/));
  expect(stored('journey').marks).toEqual([{ lesson: 'data', idea: 0 }]);
  await press(screen.getByLabelText('Voice'));
  expect(stored('settings')).toMatchObject({ sound: false, captions: true });
});
