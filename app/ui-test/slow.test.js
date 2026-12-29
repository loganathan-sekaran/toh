// On a slow device a model still leaves time for the learner's taps while it trains.
import { act, renderHook } from '@testing-library/react-native';
import { useSim } from '../useSim';

afterEach(() => { jest.useRealTimers(); });

// A model whose every step takes `cost` milliseconds. It writes down when each step began.
const lesson = (cost, began) => ({ defaults: {}, steps: 1000, speed: 2, create: () => ({ steps: 0, scores: () => ({}), step() { began.push(Date.now()); jest.setSystemTime(Date.now() + cost); this.steps++; } }) });
const train = async (cost, ms) => {
  jest.useFakeTimers();
  const began = [], given = lesson(cost, began), { result } = await renderHook(() => useSim(given, true));
  await act(async () => { result.current.setPlaying(true); });
  await act(async () => { jest.advanceTimersByTime(ms); });
  return { began, result };
};

test('steps that take long are followed by a rest that is as long', async () => {
  const { began } = await train(400, 4000);
  expect(began.length).toBeGreaterThan(3);
  for (let k = 1; k < began.length; k++) expect(began[k] - began[k - 1]).toBeGreaterThanOrEqual(800);
});

test('quick steps keep their speed, and Pause ends them', async () => {
  const { began, result } = await train(0, 5000); // "Steady" is ten in a second
  expect(began.length).toBeGreaterThanOrEqual(45);
  expect(began.length).toBeLessThanOrEqual(51);
  await act(async () => { result.current.setPlaying(false); });
  const before = began.length;
  await act(async () => { jest.advanceTimersByTime(3000); });
  expect(began.length).toBe(before);
});
