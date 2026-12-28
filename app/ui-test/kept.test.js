// What was typed or set in the lessons that train a model is there again after the app was closed.
import { fireEvent, screen } from '@testing-library/react-native';
import { openLesson, pass, press, start, stored, tab } from './app';

afterEach(() => { jest.useRealTimers(); });
const open = async (lesson, part) => { await openLesson(lesson); await tab(part); await pass(400); };
const again = async (lesson, part) => { await start({ again: true }); await open(lesson, part); };

test('a sentence that was typed is still there', async () => {
  await start({ settings: { sound: false } });
  await open('Happy or sad', 'Test');
  await fireEvent.changeText(screen.getByLabelText('Your sentence'), 'the food was cold but lovely');
  await again('Happy or sad', 'Test');
  expect(screen.getByLabelText('Your sentence').props.value).toBe('the food was cold but lovely');
});

test('own notes go into the library again, and the question is kept', async () => {
  await start({ settings: { sound: false } });
  await open('Looking things up', 'Test');
  const count = () => Number(/^(\d+)/.exec([screen.getByText(/notes in the library/).props.children].flat().join(''))[1]), before = count();
  await fireEvent.changeText(screen.getByLabelText('Your note'), 'My cat is called Pixel');
  await press(screen.getByText('Add to the library'));
  await fireEvent.changeText(screen.getByLabelText('Your question'), 'What is my cat called?');
  expect(count()).toBe(before + 1);
  await again('Looking things up', 'Test');
  expect(count()).toBe(before + 1);
  expect(screen.getByLabelText('Your question').props.value).toBe('What is my cat called?');
  expect(screen.getAllByText(/My cat is called Pixel/).length).toBeGreaterThan(0);
  // starting again with a new library takes them out for good
  await tab('Design');
  await press(screen.getByText('Start with these'));
  await tab('Test');
  await pass(400);
  expect(count()).toBe(before);
  expect(stored('tries').kept['rag.notes']).toEqual([]);
});

test('the settings chosen for a model are still chosen', async () => {
  await start({ settings: { sound: false } });
  await open('Happy or sad', 'Design');
  const radios = () => screen.getAllByRole('radio'), on = () => radios().findIndex((r) => r.props['aria-checked'] || (r.props.accessibilityState || {}).checked);
  const first = on(), other = first === 0 ? 1 : 0;
  await press(radios()[other]);
  expect(on()).toBe(other);
  expect(stored('tries').kept['design.mood']).toBeTruthy();
  await again('Happy or sad', 'Design');
  expect(on()).toBe(other);
});

test('the text to cut, the beginning of a word and the measured flower are kept as well', async () => {
  await start({ settings: { sound: false } });
  await open('Cutting text into pieces', 'Test');
  await fireEvent.changeText(screen.getByLabelText('Your text'), 'my own words');
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await open('Next letter', 'Test');
  await fireEvent.changeText(screen.getByLabelText('The beginning of a word'), 'st');
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await open('Three kinds of flower', 'Test');
  const slider = () => screen.getAllByRole('slider')[0], first = slider().props['aria-valuenow'];
  await fireEvent(slider(), 'accessibilityAction', { nativeEvent: { actionName: 'increment' } });
  expect(slider().props['aria-valuenow']).toBe(first + 1);
  await again('Three kinds of flower', 'Test');
  expect(slider().props['aria-valuenow']).toBe(first + 1);
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await open('Cutting text into pieces', 'Test');
  expect(screen.getByLabelText('Your text').props.value).toBe('my own words');
  await press(screen.getByLabelText('Back to lessons'));
  await pass(600);
  await open('Next letter', 'Test');
  expect(screen.getByLabelText('The beginning of a word').props.value).toBe('st');
});
