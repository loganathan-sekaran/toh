// A backup of everything, saved as a file and restored, also into an app that starts empty.
import { screen } from '@testing-library/react-native';
import { cardOf, pass, press, start, stored } from './app';

afterEach(() => { jest.useRealTimers(); });

const toBackup = async () => { await press(screen.getByText('Settings')); await pass(500); await press(screen.getByLabelText('Backup settings')); await pass(200); };
const HAD = { 'ai-tutor:progress': { basics: { right: 6, of: 6 }, data: { right: 4, of: 6 } }, 'ai-tutor:challenges': { best: { basics: { right: 4, of: 5 } }, days: {} }, 'ai-tutor:journey': { marks: [{ lesson: 'basics', idea: 1 }], earned: { first: '2026-12-01', perfect: '2026-12-01' } } };

test('a backup is saved as a file, and restored into an app that has nothing', async () => {
  await start({ settings: { sound: false, goal: 100 }, extra: HAD });
  await toBackup();
  await press(screen.getByText('Save a backup'));
  await pass(200);
  expect(global.files.saved.length).toBe(1);
  const uri = global.files.saved[0], text = global.files[uri];
  expect(uri).toMatch(/easy-learn-ai-backup-\d{4}-\d\d-\d\d\.json$/);
  expect(JSON.parse(text).people.first.progress.basics).toEqual({ right: 6, of: 6 });
  expect(screen.getByText(/was handed over\. Choose where to keep it\.$/)).toBeTruthy();
  // a phone with a fresh app: another name, nothing learned
  await start({ learner: { name: 'Ravi', asked: true, voiced: true, turned: true, level: 'new', grade: 'none', rating: 1, part: 0, stage: 'work' }, settings: { sound: false } });
  expect(stored('progress')).toBeNull();
  await toBackup();
  // restoring asks once more, and can be called off
  await press(screen.getByText('Restore from a backup'));
  expect(screen.getByText(/^Restoring puts the backup in the place of every profile/)).toBeTruthy();
  await press(screen.getByText('No, keep what is here'));
  expect(screen.queryByText('Yes, replace everything on this phone')).toBeNull();
  // no file chosen: nothing changes
  global.files.pick = null;
  await press(screen.getByText('Restore from a backup'));
  await press(screen.getByText('Yes, replace everything on this phone'));
  await pass(200);
  expect(screen.getByText('No file was chosen. Nothing has changed.')).toBeTruthy();
  // a file that is no backup is refused in plain words
  global.files['file:///cache/letter.txt'] = 'Dear Asha';
  global.files.pick = 'file:///cache/letter.txt';
  await press(screen.getByText('Restore from a backup'));
  await press(screen.getByText('Yes, replace everything on this phone'));
  await pass(200);
  expect(screen.getByText(/^This file cannot be read\. It is not a backup of Easy Learn AI\. Nothing has changed\.$/)).toBeTruthy();
  expect(stored('learner').name).toBe('Ravi');
  // the real one
  global.files.pick = uri;
  await press(screen.getByText('Restore from a backup'));
  await press(screen.getByText('Yes, replace everything on this phone'));
  await pass(500);
  expect(screen.getByText(/^Restored the backup of \d{4}-\d\d-\d\d: one profile, 2 quiz scores\.$/)).toBeTruthy();
  expect(stored('learner').name).toBe('Asha');
  expect(stored('progress')).toEqual(HAD['ai-tutor:progress']);
  expect(stored('settings').goal).toBe(100);
  expect(stored('challenges').best.basics).toEqual({ right: 4, of: 5 });
  // and the home screen shows it at once
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  expect((await cardOf(/^The basics\./)).props.accessibilityLabel).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\. Deep dive quiz 4 of 5\.( Labs passed: \d of \d\.)?$/);
});
