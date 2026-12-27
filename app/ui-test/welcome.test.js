// The welcome: a new learner gives a name, chooses how to hold the phone, a voice and a level, and takes a small test.
import { fireEvent, screen } from '@testing-library/react-native';
import * as ScreenOrientation from 'expo-screen-orientation';
import { heard, pass, press, start, stored, cardOf } from './app';

afterEach(() => { jest.useRealTimers(); });

test('a grown-up: name, title, portrait, voice, level, the starting test, and into the first lesson', async () => {
  await start({ learner: null });
  expect(screen.getByText('Hello! I am Professor Pico. What should I call you?')).toBeTruthy();
  await fireEvent.changeText(screen.getByLabelText('Your name'), '  ravi ');
  await press(screen.getByText('Mr'));
  await press(screen.getByText(/^I am Mr /));
  expect(stored('learner')).toMatchObject({ asked: true, title: 'Mr' });
  const name = stored('learner').name;
  // how to hold the phone: portrait is chosen to begin with
  expect(screen.getByText(/How do you like to hold the phone/)).toBeTruthy();
  await press(screen.getByLabelText(/^Landscape\./));
  expect(ScreenOrientation.lockAsync).toHaveBeenLastCalledWith(ScreenOrientation.OrientationLock.LANDSCAPE);
  await press(screen.getByLabelText(/^Portrait\./));
  await press(screen.getByText('Go on in portrait'));
  expect(stored('settings').screen).toBe('tall');
  expect(stored('learner').turned).toBe(true);
  // the voice, and its speed
  expect(screen.getByText('How fast I speak')).toBeTruthy();
  heard();
  await press(screen.getByText('1.25×'));
  expect(stored('settings').rate).toBe('faster');
  expect(heard().join(' ')).toMatch(/I am Professor Pico/);
  await press(screen.getByText('I like it this way'));
  expect(stored('learner').voiced).toBe(true);
  // the level, and the test
  await press(screen.getByText('I have some experience'));
  await press(screen.getByText('Start the test: 5 questions'));
  for (let i = 0; i < 5; i++) {
    expect(screen.getByText(`Question ${i + 1} of 5`)).toBeTruthy();
    await press(screen.getAllByRole('radio')[1]);
    await press(screen.getAllByRole('radio')[0]); // changed my mind
    await press(screen.getByText('Check answer A'));
    await press(screen.getByText(i < 4 ? 'Next question' : 'See where I begin'));
  }
  const learner = stored('learner');
  expect(learner).toMatchObject({ level: 'some', grade: 'none', rating: 5, name });
  expect(learner.test.of).toBe(5);
  await press(screen.getByText('Start this lesson'));
  await pass(800);
  expect(screen.getByLabelText('Back to lessons')).toBeTruthy();
});

test('for a child: no name, a class, a rating and no test', async () => {
  await start({ learner: null, settings: { sound: false } });
  await press(screen.getByText('Go on without a name'));
  await press(screen.getByText('Go on in portrait'));
  await press(screen.getByText('Go on without a voice'));
  await press(screen.getByText(/Setting it up for a child/));
  await press(screen.getByLabelText('Class 4'));
  await press(screen.getByLabelText('5 out of 10'));
  await press(screen.getByText('No test. Start with the first lesson'));
  expect(stored('learner')).toMatchObject({ grade: '4', name: '', part: 0 });
  await press(screen.getByText('See all lessons first'));
  await pass(800);
  expect(await cardOf(/^What is AI\?/)).toBeTruthy(); // the name of the basics for the young
  // a child is spoken to more slowly until a speed is chosen
  expect(stored('settings').rate ?? null).toBeNull();
});

test('a beginner needs no test, and Back leads back', async () => {
  await start({ learner: null, settings: { sound: false } });
  await press(screen.getByText('Go on without a name'));
  await press(screen.getByText('Go on in portrait'));
  await press(screen.getByText('Go on without a voice'));
  await press(screen.getByText('I have expertise'));
  await press(screen.getByText('‹ Back'));
  await press(screen.getByText('I am new'));
  expect(stored('learner')).toMatchObject({ level: 'new', rating: 0 });
  expect(screen.getByText(/You begin with the first lesson/)).toBeTruthy();
});
