// On a slow device a model still leaves time for the learner's taps while it trains.
import { act, renderHook } from '@testing-library/react-native';
import { PART, READ, useSim } from '../useSim';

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

test('a model with parts shows the first two corrections part by part, and then goes on by itself', async () => {
  jest.useFakeTimers();
  const parts = [], steps = [], given = { defaults: {}, steps: 1000, speed: 2, create: () => ({ steps: 0, part: 0, inParts: true, scores: () => ({}), step() { this.steps++; steps.push(this.slow); }, walk() { this.part++; parts.push(this.slow); if (this.part % 7) return false; this.steps++; return true; } }) };
  const { result } = await renderHook(() => useSim(given, true, true));
  expect(result.current.parts).toBe(true);
  await act(async () => { result.current.step(); });
  expect([parts.length, steps.length]).toEqual([1, 0]);
  await act(async () => { result.current.setPlaying(true); });
  await act(async () => { jest.advanceTimersByTime(200 + READ * 6 + PART * 5); });
  expect(steps).toEqual([]); expect(parts.length).toBe(13); // seven that can be read, then quicker
  await act(async () => { jest.advanceTimersByTime(PART * 3); });
  expect(parts.length).toBe(14); expect(steps.length).toBeGreaterThan(5); expect(steps.includes(true)).toBe(false);
  // the lowest speed goes part by part again
  const before = steps.length;
  await act(async () => { result.current.setSpeed(0); });
  await act(async () => { jest.advanceTimersByTime(READ * 3); });
  expect(steps.length).toBe(before); expect(parts.length).toBe(17);
});
