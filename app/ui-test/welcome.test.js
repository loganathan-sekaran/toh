// The welcome: a new learner gives a name, chooses how to hold the phone, a voice and a level, and takes a small test.
import { fireEvent, screen } from '@testing-library/react-native';
import * as ScreenOrientation from 'expo-screen-orientation';
import { LEARNER, heard, pass, press, start, stored, cardOf } from './app';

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
  // who is learning: everybody is asked, and school maths is taken as known until it is switched off
  expect(screen.getByText(/^Nice to meet you, Mr Ravi! Who is learning\?$/i)).toBeTruthy();
  await press(screen.getByLabelText(/^Finished with studies\./));
  expect(screen.getByLabelText(/^School maths\./).props.accessibilityState.checked).toBe(true);
  expect(screen.getByText(/^Left out: Numbers you need\./)).toBeTruthy();
  await press(screen.getByLabelText(/^School maths\./));
  expect(screen.getByText(/^Nothing is left out/)).toBeTruthy();
  await press(screen.getByLabelText(/^School maths\./));
  await press(screen.getByLabelText(/^Writing software\./));
  expect(screen.getByText(/^Left out: Rules or learning, Numbers you need\./)).toBeTruthy();
  await press(screen.getByText('Go on'));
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
  expect(learner).toMatchObject({ level: 'some', grade: 'none', rating: 5, name, stage: 'work', knows: ['maths', 'software'] });
  expect(learner.test.of).toBe(5);
  await press(screen.getByText('Start this lesson'));
  await pass(800);
  expect(screen.getByLabelText('Back to lessons')).toBeTruthy();
});

test('for a child: no name, an age, a rating and no test', async () => {
  await start({ learner: null, settings: { sound: false } });
  await press(screen.getByText('Go on without a name'));
  await press(screen.getByText('Go on in portrait'));
  await press(screen.getByText('Go on without a voice'));
  await press(screen.getByLabelText(/^At secondary school\./));
  expect(screen.getByLabelText('12 years old')).toBeTruthy();
  await press(screen.getByText('‹ Back')); // the wrong one
  await press(screen.getByLabelText(/^At primary school\./));
  await press(screen.getByLabelText('9 years old'));
  await press(screen.getByText('‹ Back'));
  await press(screen.getByLabelText('9 years old'));
  await press(screen.getByLabelText('5 out of 10'));
  await press(screen.getByText('No test. Start with the first lesson'));
  expect(stored('learner')).toMatchObject({ grade: '4', name: '', part: 0, stage: 'primary', knows: [] });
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
  await press(screen.getByLabelText(/^At college or university\./));
  await press(screen.getByText('Go on'));
  await press(screen.getByText('I have expertise'));
  await press(screen.getByText('‹ Back'));
  await press(screen.getByText('I am new'));
  expect(stored('learner')).toMatchObject({ level: 'new', rating: 0, stage: 'college' });
  expect(screen.getByText(/You begin with the first lesson/)).toBeTruthy();
});

test('a small child is not asked for the age, and Back leads to the stages', async () => {
  await start({ learner: null, settings: { sound: false } });
  await press(screen.getByText('Go on without a name'));
  await press(screen.getByText('Go on in portrait'));
  await press(screen.getByText('Go on without a voice'));
  await press(screen.getByLabelText(/^A small child\./));
  expect(screen.getByText('How much do you know about robots that learn?')).toBeTruthy();
  await press(screen.getByText('‹ Back'));
  await press(screen.getByLabelText(/^A small child\./));
  await press(screen.getByText('No test. Start with the first lesson'));
  expect(stored('learner')).toMatchObject({ grade: 'kg', stage: 'small' });
});

test('someone who used the app before is asked once who is learning, and keeps level and progress', async () => {
  const before = { ...LEARNER, stage: null, knows: undefined, part: 1 }, progress = { basics: { right: 6, of: 6 }, numbers: { right: 6, of: 6 } };
  await start({ learner: before, settings: { sound: false }, extra: { 'ai-tutor:progress': progress } });
  expect(screen.getByText(/One new question/)).toBeTruthy();
  expect(screen.queryByText('‹ Back')).toBeNull(); // it cannot be left out
  await press(screen.getByLabelText(/^Finished with studies\./));
  await press(screen.getByText('Go on'));
  await pass(800);
  expect(stored('learner')).toMatchObject({ stage: 'work', knows: ['maths'], level: 'some', part: 1, name: 'Asha' });
  expect(stored('progress')).toEqual(progress);
  // what is known already has a page of its own, and its stars still count
  expect(screen.getAllByLabelText(/6 stars/).length).toBeGreaterThan(0);
  await press(screen.getByLabelText('1 more lesson, not on your way'));
  expect(screen.getByText('Extra lessons')).toBeTruthy();
  expect(screen.getByLabelText(/^Numbers you need\./)).toBeTruthy();
});

test('a child who chose a class before is not asked again', async () => {
  await start({ learner: { ...LEARNER, stage: null, level: 'child', grade: '7' }, settings: { sound: false } });
  expect(screen.queryByText(/One new question/)).toBeNull();
  expect(screen.getByLabelText('Age 12. Change it')).toBeTruthy();
});
