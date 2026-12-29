// The backup in Google Drive: signing in, saving, saving by itself, restoring on another phone, signing out.
import { screen } from '@testing-library/react-native';
import { openLesson, option, pass, press, start, stored, tab } from './app';

afterEach(() => { jest.useRealTimers(); global.fetch = undefined; });

// A stand-in for the Drive of one account: the hidden folder of the app, with at most one file.
function drive(file = null) {
  const state = { file, asked: [], clock: Date.parse('2026-12-27T10:00:00Z'), fail: null };
  const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => body });
  global.fetch = async (url, options = {}) => {
    state.asked.push(`${options.method || 'GET'} ${url.split('?')[0].replace('https://www.googleapis.com', '')}`);
    if (state.fail) return { ok: false, status: state.fail };
    if (options.headers.Authorization !== 'Bearer good') return { ok: false, status: 401 };
    if (options.method === 'PATCH') { state.clock += 60000; state.file = { id: 'f1', text: options.body, modifiedTime: new Date(state.clock).toISOString() }; return ok({ id: 'f1', modifiedTime: state.file.modifiedTime }); }
    if (options.method === 'POST') { state.clock += 60000; state.file = { id: 'f1', text: options.body.split('\r\n\r\n')[2].split('\r\n--')[0], modifiedTime: new Date(state.clock).toISOString() }; return ok({ id: 'f1', modifiedTime: state.file.modifiedTime }); }
    if (/files\/f1/.test(url)) return state.file ? ok(state.file.text) : { ok: false, status: 404 };
    return ok({ files: state.file ? [{ id: 'f1', modifiedTime: state.file.modifiedTime }] : [] });
  };
  return state;
}
const toBackup = async () => { await press(screen.getByText('Settings')); await pass(500); await press(screen.getByLabelText('Backup settings')); await pass(200); };
const HAD = { 'ai-tutor:progress': { basics: { right: 6, of: 6 } }, 'ai-tutor:journey': { earned: { first: '2026-12-01', perfect: '2026-12-01' } } };
const settle = async () => { for (let i = 0; i < 6; i++) await pass(50); };

test('signing in saves this phone to an empty Drive, and asks only for the folder of the app', async () => {
  const d = drive();
  global.google.signedIn = null; global.google.account = { email: 'asha@example.com', name: 'Asha' };
  await start({ settings: { sound: false }, extra: HAD });
  await toBackup();
  expect(screen.getByText(/The app can see nothing else in your Drive\.$/)).toBeTruthy();
  await press(screen.getByText('Sign in with Google'));
  await settle();
  expect(global.google.configured.scopes).toEqual(['https://www.googleapis.com/auth/drive.appdata']);
  expect(screen.getByText('Signed in as asha@example.com. This phone is saved to your Drive.')).toBeTruthy();
  expect(JSON.parse(d.file.text).people.first.progress.basics).toEqual({ right: 6, of: 6 });
  expect(stored('sync')).toMatchObject({ email: 'asha@example.com', at: d.file.modifiedTime });
  // signing out leaves the backup where it is
  await press(screen.getByText('Sign out of Google'));
  await settle();
  expect(screen.getByText('Signed out. The backup stays in your Drive.')).toBeTruthy();
  expect(stored('sync').email).toBeNull();
  expect(d.file).toBeTruthy();
  expect(screen.getByText('Sign in with Google')).toBeTruthy();
});

test('turning back at the sign-in changes nothing, and a failure is said in a line that stays', async () => {
  const d = drive();
  global.google.signedIn = null; global.google.account = null;
  await start({ settings: { sound: false } });
  await toBackup();
  await press(screen.getByText('Sign in with Google'));
  await settle();
  expect(screen.getByText('You did not sign in. Nothing has changed.')).toBeTruthy();
  expect(stored('sync')).toBeNull();
  global.google.account = { email: 'asha@example.com', name: 'Asha' };
  d.fail = 500;
  await press(screen.getByText('Sign in with Google'));
  await settle();
  expect(screen.getByText('Google Drive did not answer as expected (500).')).toBeTruthy();
  await pass(120000);
  expect(screen.getByText('Google Drive did not answer as expected (500).')).toBeTruthy(); // it does not go away
});

test('on another phone the backup in the Drive is offered, restored after asking once more, and then kept up by itself', async () => {
  const first = { kind: 'easy-learn-ai-backup', version: 1, made: '2026-12-26', profiles: { active: 'first', list: ['first'] }, themes: { own: [] },
    people: { first: { learner: { name: 'Asha', asked: true, voiced: true, turned: true, level: 'some', grade: 'none', rating: 5, part: 0, stage: 'work' }, settings: { sound: false, stars: 0, effects: 'off' }, progress: { basics: { right: 5, of: 6 }, data: { right: 4, of: 6 } }, journey: {} } } };
  const d = drive({ id: 'f1', text: JSON.stringify(first), modifiedTime: '2026-12-26T08:00:00.000Z' });
  global.google.signedIn = null; global.google.account = { email: 'asha@example.com', name: 'Asha' };
  await start({ learner: { name: 'New', asked: true, voiced: true, turned: true, level: 'new', grade: 'none', rating: 1, part: 0, stage: 'work' }, settings: { sound: false } });
  await toBackup();
  await press(screen.getByText('Sign in with Google'));
  await settle();
  // nothing is written over what the Drive holds
  expect(screen.getByText(/^Signed in as asha@example\.com\. Your Drive holds a backup of 26 December 2026, \d\d:\d\d\. Restore it, or save this phone over it\.$/)).toBeTruthy();
  expect(JSON.parse(d.file.text).people.first.learner.name).toBe('Asha');
  expect(d.asked.some((a) => a.startsWith('PATCH') || a.startsWith('POST'))).toBe(false);
  await press(screen.getByText('Restore from Drive'));
  expect(screen.getByText(/^Restoring puts the backup from your Drive in the place of every profile/)).toBeTruthy();
  await press(screen.getByText('Yes, replace everything on this phone'));
  await settle();
  expect(screen.getByText('Restored from your Drive: one profile, 2 quiz scores.')).toBeTruthy();
  expect(stored('learner').name).toBe('Asha');
  expect(stored('progress').data).toEqual({ right: 4, of: 6 });
  expect(stored('sync')).toMatchObject({ email: 'asha@example.com', at: '2026-12-26T08:00:00.000Z', newer: null });
  // after something is learned, the Drive gets it without being asked
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await openLesson('The basics');
  await press(screen.getByLabelText('Next page'));
  await pass(500);
  expect(d.asked.some((a) => a.startsWith('PATCH'))).toBe(false); // not at once
  await pass(25000);
  await settle();
  expect(d.asked.some((a) => a.startsWith('PATCH'))).toBe(true);
  expect(JSON.parse(d.file.text).people.first.journey.heard.basics).toBeGreaterThanOrEqual(2);
  expect(stored('sync').at).toBe(d.file.modifiedTime);
});

test('a backup that another phone wrote in the meantime is not written over without asking', async () => {
  const d = drive({ id: 'f1', text: '{"kind":"easy-learn-ai-backup","version":1,"profiles":{"active":"first","list":["first"]},"people":{"first":{}}}', modifiedTime: '2026-12-27T09:00:00.000Z' });
  global.google.signedIn = { email: 'asha@example.com', name: 'Asha' };
  // this phone last saw the Drive at eight, and the file is from nine
  await start({ settings: { sound: false }, extra: { ...HAD, 'ai-tutor:sync': { email: 'asha@example.com', name: 'Asha', auto: true, at: '2026-12-27T08:00:00.000Z' } } });
  await settle();
  expect(stored('sync').newer).toBe('2026-12-27T09:00:00.000Z');
  await openLesson('The basics');
  await press(screen.getByLabelText('Next page'));
  await pass(25000);
  await settle();
  expect(d.asked.some((a) => a.startsWith('PATCH'))).toBe(false); // saving by itself holds back
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await toBackup();
  expect(screen.getByText(/^Your Drive holds a backup of 27 December 2026, \d\d:\d\d that did not come from this phone as it is now\./)).toBeTruthy();
  await press(screen.getByText('Save this phone over it'));
  await settle();
  expect(screen.getByText(/^Saved to your Drive: 27 December 2026, \d\d:\d\d\.$/)).toBeTruthy();
  expect(JSON.parse(d.file.text).people.first.progress.basics).toEqual({ right: 6, of: 6 });
  expect(stored('sync').newer).toBeNull();
  // "Only when I say" stops the saving by itself
  await press(screen.getByText('Only when I say'));
  expect(stored('sync').auto).toBe(false);
});

test('a finished quiz is saved at once, a failed save is said and tried again, and what is unsaved is caught up when the app opens', async () => {
  const d = drive({ id: 'f1', text: '{}', modifiedTime: '2026-12-27T08:00:00.000Z' });
  global.google.signedIn = { email: 'asha@example.com', name: 'Asha' };
  const signedInBefore = { 'ai-tutor:sync': { email: 'asha@example.com', name: 'Asha', auto: true, at: '2026-12-27T08:00:00.000Z' } };
  await start({ settings: { sound: false }, extra: signedInBefore });
  await settle();
  await openLesson('The basics');
  await tab('Quiz');
  for (let i = 0; i < 6; i++) { await press(screen.getAllByRole('radio')[0]); await press(screen.getByText(/^Check answer [A-D]$/)); await press(screen.getByText(/^Next question$|^See my score$|^Try the/)); }
  for (let i = 0; i < 6 && screen.queryAllByRole('radio').length; i++) { await press(screen.getAllByRole('radio')[0]); await press(screen.getByText(/^Check answer [A-D]$/)); await press(screen.getByText(/^Next question$|^See my score$/)); }
  // the quiz is over: within moments its score is in the Drive, without waiting the usual while
  const before = d.asked.filter((a) => a.startsWith('PATCH')).length;
  await pass(3000);
  await settle();
  expect(d.asked.filter((a) => a.startsWith('PATCH')).length).toBeGreaterThan(before);
  expect(JSON.parse(d.file.text).people.first.progress.basics.of).toBe(6);
  expect(stored('sync')).toMatchObject({ pending: false, error: null });
  // Drive fails: the change stays marked as unsaved, and the failure is kept in words
  d.fail = 500;
  await press((await option('Take the quiz again')));
  await press(screen.getAllByRole('radio')[0]);
  await press(screen.getByText(/^Check answer [A-D]$/));
  await pass(25000);
  await settle();
  expect(stored('sync')).toMatchObject({ pending: true, error: 'Google Drive did not answer as expected (500).' });
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await toBackup();
  expect(screen.getByText(/^The last save by itself did not work: Google Drive did not answer as expected \(500\)\. It will be tried again\.$/)).toBeTruthy();
  expect(screen.getByText(/^Something is not saved yet\./)).toBeTruthy();
  // the app is opened again with Drive working: what was unsaved is caught up without being asked
  d.fail = null;
  const saves = d.asked.filter((a) => a.startsWith('PATCH')).length;
  await start({ again: true });
  await settle();
  await pass(500);
  await settle();
  expect(d.asked.filter((a) => a.startsWith('PATCH')).length).toBe(saves + 1);
  expect(stored('sync')).toMatchObject({ pending: false, error: null });
});

test('a web page offers no sign-in, and says so to whatever asks', async () => {
  const web = require('../google.web');
  expect(web.canSignIn).toBe(false);
  expect(await web.signIn()).toBeNull();
  expect(await web.signedIn()).toBeNull();
  await web.signOut();
  await expect(web.token()).rejects.toThrow('No sign-in on a web page.');
});
