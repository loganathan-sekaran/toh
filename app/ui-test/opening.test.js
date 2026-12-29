// The opening, which is shown once when the app starts. This file starts the app only once, because
// the opening does not come again.
import { act, fireEvent, render, screen } from '@testing-library/react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import App from '../App';

afterEach(() => { jest.useRealTimers(); });
const pass = async (ms) => { await act(async () => { jest.advanceTimersByTime(ms); }); };

test('the opening, where a spoken greeting is asked for, greets by name, waits for the greeting to end, and says nothing once it is skipped', async () => {
  jest.useFakeTimers();
  AsyncStorage.kept['ai-tutor:learner'] = JSON.stringify({ name: 'Asha', asked: true, voiced: true, turned: true, level: 'some', grade: 'none', rating: 5, part: 0, stage: 'work', knows: [], toured: true });
  AsyncStorage.kept['ai-tutor:settings'] = JSON.stringify({ sound: true, effects: 'off', greet: true, testing: false });
  AsyncStorage.kept['ai-tutor:met'] = JSON.stringify({ times: 3 });
  global.voice.reset();
  await render(<App />);
  await pass(100);
  expect(screen.getAllByText('Hello, Asha!').length).toBeGreaterThan(0);
  expect(JSON.parse(AsyncStorage.kept['ai-tutor:met']).times).toBe(4);
  // he begins to speak, and the opening stays for as long as he speaks
  await pass(1000);
  expect(global.voice.said).toEqual(['Hello, Asha! It is me, Professor Pico.']);
  await act(async () => { global.voice.start(); });
  await pass(6000);
  expect(screen.queryByLabelText(/^Easy Learn AI\./)).toBeTruthy();
  // a tap skips it, and cuts him off
  await fireEvent.press(screen.getByLabelText(/^Easy Learn AI\./));
  await pass(1000);
  expect(global.voice.said).toEqual(['Hello, Asha! It is me, Professor Pico.', '(stopped)']);
  expect(screen.queryByLabelText(/^Easy Learn AI\./)).toBeNull();
  expect(screen.getByText('Settings')).toBeTruthy();
});
