// The app opens without a spoken greeting, and one button makes everything quiet.
import { act, render, screen } from '@testing-library/react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import App from '../App';
import { pass, press, start, stored } from './app';

afterEach(() => { jest.useRealTimers(); });

test('the opening shows the greeting and does not say it, unless that was asked for', async () => {
  jest.useFakeTimers();
  AsyncStorage.kept['ai-tutor:learner'] = JSON.stringify({ name: 'Asha', asked: true, voiced: true, turned: true, level: 'some', grade: 'none', rating: 5, part: 0, stage: 'work', knows: [], toured: true });
  AsyncStorage.kept['ai-tutor:settings'] = JSON.stringify({ sound: true, effects: 'off', testing: false });
  AsyncStorage.kept['ai-tutor:met'] = JSON.stringify({ times: 3 });
  global.voice.reset();
  await render(<App />);
  await act(async () => { jest.advanceTimersByTime(100); });
  expect(screen.getAllByText('Hello, Asha!').length).toBeGreaterThan(0);
  // nothing is said, and the home screen comes by itself when the picture has been seen
  await act(async () => { jest.advanceTimersByTime(5000); });
  expect(global.voice.said).toEqual([]);
  expect(screen.queryByLabelText(/^Easy Learn AI\./)).toBeNull();
  expect(screen.getByText('Settings')).toBeTruthy();
});

test('the mute button on the home screen turns voice and sounds off, and the next press brings them back', async () => {
  await start({ settings: { sound: true, effects: 'full', captions: false } });
  await press(screen.getByLabelText('Mute everything'));
  expect(stored('settings')).toMatchObject({ sound: false, effects: 'off', captions: true, muted: { sound: true, effects: 'full', captions: false } });
  const button = screen.getByLabelText('Everything is muted. Turn the sound back on');
  expect(button.props.accessibilityState.checked).toBe(true);
  await press(button);
  expect(stored('settings')).toMatchObject({ sound: true, effects: 'full', captions: false, muted: null });
  expect(screen.getByLabelText('Mute everything')).toBeTruthy();
});

test('Settings has the mute button at its top, a picture on every group, and the choice of a spoken greeting', async () => {
  await start({ settings: { sound: true, effects: 'soft' } });
  await press(screen.getByText('Settings'));
  await pass(400);
  const tabs = screen.getAllByRole('tab').filter((t) => /settings$/.test(t.props.accessibilityLabel || ''));
  expect(tabs.length).toBe(8);
  const pictures = (node) => (node.type === 'Image' ? 1 : 0) + (node.children || []).filter((child) => typeof child !== 'string').reduce((sum, child) => sum + pictures(child), 0);
  for (const tab of tabs) expect(pictures(tab)).toBe(1);
  // muted from here, it says so on the button
  await press(screen.getAllByText('Mute').pop());
  expect(stored('settings').sound).toBe(false);
  expect(screen.getAllByText('Muted').length).toBeGreaterThan(0);
  await press(screen.getAllByText('Muted').pop());
  expect(stored('settings').sound).toBe(true);
  // the greeting is chosen in the Voice group
  await press(screen.getByLabelText('Voice settings'));
  await pass(300);
  expect(screen.getByText('When the app opens')).toBeTruthy();
  expect(stored('settings').greet).toBe(false);
  await press(screen.getByText('Say hello aloud'));
  expect(stored('settings').greet).toBe(true);
  await press(screen.getByText('No spoken greeting'));
  expect(stored('settings').greet).toBe(false);
  // the Sounds group explains the mute and has the button too
  await press(screen.getByLabelText('Sounds settings'));
  await pass(300);
  expect(screen.getByText('Mute everything')).toBeTruthy();
});
