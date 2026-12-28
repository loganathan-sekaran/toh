// The tour at the start: it comes once, can be skipped, and can be taken again from Settings.
import { screen } from '@testing-library/react-native';
import { LEARNER, pass, press, start, stored } from './app';
import { STEPS } from '../core/tour';

beforeAll(() => { global.tour = 'keep'; });
afterAll(() => { global.tour = undefined; });
afterEach(() => { jest.useRealTimers(); });

const fresh = { ...LEARNER, toured: false };

test('a learner who has not seen the tour gets it over the home screen, page by page', async () => {
  await start({ learner: fresh, settings: { sound: false } });
  expect(screen.getByText(`Tour: 1 of ${STEPS.length}`)).toBeTruthy();
  expect(screen.getByText('A quick tour')).toBeTruthy();
  expect(screen.queryByText('‹ Back')).toBeNull();
  // it stays for as long as it is not answered
  await pass(60000);
  expect(screen.getByText('A quick tour')).toBeTruthy();
  for (let k = 1; k < STEPS.length; k++) {
    await press(screen.getByText('Next ›'));
    expect(screen.getByText(`Tour: ${k + 1} of ${STEPS.length}`)).toBeTruthy();
    expect(screen.getByText(STEPS[k].title)).toBeTruthy();
    expect(screen.getByText(STEPS[k].text)).toBeTruthy();
  }
  // back and forth
  await press(screen.getByText('‹ Back'));
  expect(screen.getByText(STEPS[STEPS.length - 2].title)).toBeTruthy();
  await press(screen.getByText('Next ›'));
  // the last page has no Skip, and its button ends the tour
  expect(screen.queryByLabelText('Skip the tour')).toBeNull();
  expect(stored('learner').toured).toBe(false);
  await press(screen.getByText('Start learning'));
  expect(screen.queryByText(/^Tour: /)).toBeNull();
  expect(stored('learner').toured).toBe(true);
  // and it does not come again when the app is opened once more
  await start({ again: true });
  expect(screen.queryByText(/^Tour: /)).toBeNull();
});

test('"Skip the tour" ends it at once, and Settings offers it again', async () => {
  await start({ learner: fresh, settings: { sound: false } });
  await press(screen.getByLabelText('Skip the tour'));
  expect(screen.queryByText(/^Tour: /)).toBeNull();
  expect(stored('learner').toured).toBe(true);
  await press(screen.getByText('Settings'));
  await pass(400);
  await press(screen.getByText('Take the tour'));
  await pass(400);
  expect(screen.getByText('A quick tour')).toBeTruthy();
  await press(screen.getByLabelText('Skip the tour'));
  expect(screen.queryByText(/^Tour: /)).toBeNull();
});

test('the tour waits while a new learner is still being asked who they are', async () => {
  await start({ learner: null });
  expect(screen.queryByText(/^Tour: /)).toBeNull();
});
