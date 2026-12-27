// The settings: each choice is kept, and does what it says.
import { fireEvent, screen, within } from '@testing-library/react-native';
import * as ScreenOrientation from 'expo-screen-orientation';
import * as Notifications from 'expo-notifications';
import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import { heard, pass, press, start, stored, tapAll } from './app';

afterEach(() => { jest.useRealTimers(); });
const open = async (settings) => { await start({ settings: { sound: false, ...settings } }); await press(screen.getByText('Settings')); await pass(500); };
// The settings are in groups, side by side.
const group = async (name) => { await press(screen.getByLabelText(`${name} settings`)); await pass(200); };

test('light and dark, captions, and how the captions look', async () => {
  await open();
  await group('Look');
  await press(screen.getByText('Dark'));
  expect(stored('settings').theme).toBe('dark');
  await press(screen.getByText('System'));
  expect(stored('settings').theme).toBe('auto');
  await group('Captions');
  expect(screen.getByText('Background transparency')).toBeTruthy();
  await press(within(screen.getByLabelText('Text colour')).getByLabelText('Yellow'));
  await press(within(screen.getByLabelText('Background colour')).getByLabelText('Purple'));
  await fireEvent(screen.getByLabelText('Background transparency'), 'accessibilityAction', { nativeEvent: { actionName: 'increment' } });
  expect(stored('settings').caption).toMatchObject({ back: '#5b3fd6', clear: 60 });
  await fireEvent(screen.getByLabelText('Background transparency'), 'accessibilityAction', { nativeEvent: { actionName: 'decrement' } });
  await group('Colours');
  await press(within(screen.getByLabelText('Highlight for the current sentence')).getByLabelText('Light blue'));
  await press(within(screen.getByLabelText('Highlight for the current word')).getByLabelText('None'));
  expect(stored('settings').caption).toMatchObject({ ink: '#ffc93c', sentence: '#8fc7ff', word: 'none', clear: 50 });
  await pass(2000); // the preview goes from word to word
  await press(screen.getByText('Back to the usual look'));
  expect(stored('settings').caption).toMatchObject({ ink: '#ffffff', word: 'theme' });
  await group('Captions');
  await press(screen.getByText('Captions off'));
  expect(stored('settings').captions).toBe(false);
  expect(screen.queryByText('Background transparency')).toBeNull();
});

test('holding the phone, keeping the screen on, sounds, movement and the goal', async () => {
  await open();
  await group('Look');
  await press(screen.getByText('Landscape'));
  expect(ScreenOrientation.lockAsync).toHaveBeenLastCalledWith(ScreenOrientation.OrientationLock.LANDSCAPE);
  await press(screen.getByText('As I hold it'));
  expect(ScreenOrientation.unlockAsync).toHaveBeenCalled();
  await press(screen.getByText('Portrait'));
  expect(stored('settings').screen).toBe('tall');
  await press(screen.getByText('Let it sleep'));
  expect(stored('settings').awake).toBe(false);
  expect(deactivateKeepAwake).toHaveBeenCalled();
  await press(screen.getByText('Stay on'));
  expect(activateKeepAwakeAsync).toHaveBeenCalled();
  await press(screen.getByText('All keep still'));
  expect(stored('settings').calm).toBe(true);
  await group('Sounds');
  await press(screen.getByText('Louder'));
  await pass(300);
  expect(stored('settings').effects).toBe('full');
  await group('Goals');
  await press(screen.getByText('Keen: 100'));
  expect(stored('settings').goal).toBe(100);
});

test('the voice: on and off, its speed, and which voice', async () => {
  await open();
  await group('Voice');
  heard();
  await press(screen.getByText('Voice on'));
  expect(stored('settings').sound).toBe(true);
  expect(heard().join(' ')).toMatch(/Hello, Asha\. I am Professor Pico/);
  await press(screen.getByText('1.5×'));
  expect(stored('settings').rate).toBe('quick');
  await pass(3500); // the voices of the device have been found
  await press(screen.getByText(/English two/));
  expect(stored('settings').voice).toBe('en-in-x');
  await press(screen.getByText('Voice off'));
  expect(stored('settings')).toMatchObject({ sound: false, captions: true });
});

test('a reminder is asked for, and taken back', async () => {
  await open();
  await group('Goals');
  await press(screen.getByText('Remind me'));
  await pass(500);
  expect(Notifications.requestPermissionsAsync).toHaveBeenCalled();
  expect(stored('settings').remind).toBe(true);
  await press(screen.getByText('No reminder'));
  await pass(300);
  expect(stored('settings').remind).toBe(false);
});

test('nothing in the settings, the themes or the profiles breaks when it is pressed', async () => {
  await open();
  const pressed = await tapAll({ skip: /Delete|Back to lessons|^‹|^Your counters/, most: 160 });
  expect(pressed.length).toBeGreaterThan(25);
}, 120000);

test('reading quiz questions aloud is on at first, and can be turned off and on again', async () => {
  await open();
  await group('Voice');
  expect(stored('settings').readQuiz ?? null).toBe(null); // not chosen yet, which means read aloud
  await press(screen.getByText('Only when I tap'));
  expect(stored('settings').readQuiz).toBe(false);
  await press(screen.getByText('Read them aloud'));
  expect(stored('settings')).toMatchObject({ readQuiz: true, sound: true });
});

test('the groups are side by side: tabs, the arrows below, and nothing of another group is shown', async () => {
  await open();
  expect(screen.getAllByRole('tab').map((t) => t.props.accessibilityLabel)).toEqual(['You settings', 'Goals settings', 'Look settings', 'Captions settings', 'Colours settings', 'Voice settings', 'Sounds settings', 'Backup settings']);
  expect(screen.getByText('Your name')).toBeTruthy();
  expect(screen.queryByText('Daily goal')).toBeNull();
  await press(screen.getByLabelText('The next group'));
  expect(screen.getByText('Daily goal')).toBeTruthy();
  expect(screen.queryByText('Your name')).toBeNull();
  await press(screen.getByLabelText('The next group'));
  expect(screen.getByText('Portrait or landscape')).toBeTruthy();
  await press(screen.getByLabelText('The group before'));
  expect(screen.getByText('Daily goal')).toBeTruthy();
  await group('Sounds');
  expect(screen.getByText('Music and sounds')).toBeTruthy();
  await group('Backup');
  expect(screen.getByText('Save a backup')).toBeTruthy();
  expect(screen.getByLabelText('The next group').props.accessibilityState.disabled).toBe(true);
});

test('the stars a lesson needs before the next one opens are chosen under Goals', async () => {
  await start({ settings: { sound: false, stars: undefined } });
  await press(screen.getByText('Settings'));
  await pass(500);
  await group('Goals');
  expect(screen.getByText('Stars to go on')).toBeTruthy();
  await press(screen.getByText('★★'));
  expect(stored('settings').stars).toBe(2);
  await press(screen.getByText('All open'));
  expect(stored('settings').stars).toBe(0);
  await press(screen.getByText('★'));
  expect(stored('settings').stars).toBe(1);
});
