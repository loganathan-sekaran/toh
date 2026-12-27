// The quiz: an answer is chosen, can be changed, and counts only when it is checked. What was missed
// comes once more at the end, without points.
import { screen } from '@testing-library/react-native';
import { openLesson, pass, press, start, stored, tab } from './app';
import { PRACTICE } from '../practice';

// Only questions that are written out, so that the test can know the right answer.
jest.mock('../practice', () => {
  const real = jest.requireActual('../practice');
  const written = (round) => round.every((q) => typeof real.PRACTICE[q.from.lesson][q.from.index] !== 'function');
  return { ...real, buildRound: (...given) => { for (let k = 0; k < 200; k++) { const round = real.buildRound(...given); if (written(round)) return round; } return real.buildRound(...given); } }; // a small bank has made-up ones in every round
});

afterEach(() => { jest.useRealTimers(); });

const BANK = Object.values(PRACTICE).flat().filter((item) => typeof item !== 'function');
const textOf = (node) => (typeof node === 'string' ? node : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
async function answer(right) {
  const radios = screen.getAllByRole('radio'), ask = screen.getAllByRole('header').map(textOf).find((t) => BANK.some((q) => q.ask === t));
  const question = BANK.find((q) => q.ask === ask);
  const good = radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)));
  const pick = right ? good : (good + 1) % radios.length;
  await press(radios[pick]);
  return pick;
}
const check = async () => { await press(screen.getByText(/^Check answer [A-D]$/)); };

async function toQuiz() {
  await start({ settings: { sound: false } });
  await openLesson('The basics');
  await tab('Quiz');
}

test('a tap only chooses: it can be changed, and nothing counts before Check', async () => {
  await toQuiz();
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
  expect(screen.getByText('Check')).toBeTruthy(); // not yet to be pressed
  const wrong = await answer(false);
  expect(screen.getByText(`Check answer ${'ABCD'[wrong]}`)).toBeTruthy();
  expect(screen.queryByText(/Correct|Not quite/)).toBeNull();
  const right = await answer(true);
  expect(screen.getByText(`Check answer ${'ABCD'[right]}`)).toBeTruthy();
  await check();
  expect(screen.getByText(/Correct, Asha\. \+10 points/)).toBeTruthy();
  expect(screen.getByText('Next question')).toBeTruthy();
  expect(stored('journey').points[Object.keys(stored('journey').points)[0]]).toBeGreaterThanOrEqual(10);
});

test('a wrong answer does not show the right one, and comes again at the end without points', async () => {
  await toQuiz();
  await answer(false); await check();
  expect(screen.getByText(/Not quite, Asha\. You can try this one again at the end\./)).toBeTruthy();
  expect(screen.queryByText(/^✓ /)).toBeNull();
  await press(screen.getByText('Next question'));
  for (let i = 1; i < 6; i++) { await answer(true); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'Try the missed one again')); }
  const before = stored('journey').points;
  expect(screen.getByText('Second try: question 1 of 1')).toBeTruthy();
  expect(screen.getByText(/It adds no points, and your score stays as it is/)).toBeTruthy();
  await answer(true); await check();
  expect(screen.getByText(/Correct this time, Asha\./)).toBeTruthy();
  expect(stored('journey').points).toEqual(before);
  await press(screen.getByText('See my score'));
  await pass(3000);
  expect(screen.getByText('5 of 6 correct, Asha')).toBeTruthy();
  expect(screen.getByLabelText('Your score: 5 of 6')).toBeTruthy(); // large, in the middle
  expect(screen.getByText(/On the second try you got 1 of 1/)).toBeTruthy();
  expect(stored('progress').basics).toEqual({ right: 5, of: 6 });
  // passed with one mistake: the next lesson is offered
  expect(screen.getByLabelText('Next lesson: Data and datasets')).toBeTruthy();
});

test('a quiz that is not passed says so, and can be taken again', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) { await answer(i > 2); await check(); await press(screen.getByText(i < 5 ? 'Next question' : /^Try the 3 missed ones again$/)); }
  for (let i = 0; i < 3; i++) { await answer(false); await check(); expect(screen.getByText(/The right answer is marked, with the reason/)).toBeTruthy(); await press(screen.getByText(i < 2 ? 'Next question' : 'See my score')); }
  await pass(3000);
  expect(screen.getByText('3 of 6 correct, Asha')).toBeTruthy();
  expect(screen.getByText(/To pass, take the whole quiz again/)).toBeTruthy();
  await press(screen.getByText('Take the quiz again'));
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
});

test('a perfect quiz opens the next lesson from its card', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) { await answer(true); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'See my score')); }
  await pass(3000);
  expect(screen.getByText('All correct, Asha')).toBeTruthy();
  // the way on to the next lesson stays at the bottom, outside what scrolls
  expect(scrolls(screen.getByLabelText(/^Next lesson: /))).toBe(false);
  expect(scrolls(screen.getByText('All correct, Asha'))).toBe(true);
  expect(stored('progress').basics).toEqual({ right: 6, of: 6 });
  await press(screen.getByLabelText('Next lesson: Data and datasets'));
  await pass(600);
  expect(screen.getByText('Data and datasets')).toBeTruthy();
});

test('the speaker button reads the question and its lettered answers, begins again, and can be stopped', async () => {
  await toQuiz(); // the voice is off for the lessons, and the button still works
  const { heard, speak } = require('./app');
  heard();
  await press(screen.getByLabelText('Read aloud'));
  const [first] = heard().filter((t) => t !== '(stopped)');
  expect(first).toMatch(/\? A: .+ B: .+ C: /);
  // while he reads, the button begins again from the start, and another one stops him
  expect(screen.queryByLabelText('Read aloud')).toBeNull();
  await press(screen.getByLabelText('Read again from the start'));
  expect(heard()).toEqual(['(stopped)', first]);
  await press(screen.getByLabelText('Stop reading'));
  expect(heard()).toEqual(['(stopped)']);
  expect(screen.queryByLabelText('Stop reading')).toBeNull(); // nothing to stop any more
  await pass(5000);
  expect(heard()).toEqual([]); // and he stays quiet
  // read once more, to its end: then there is nothing to stop either
  await press(screen.getByLabelText('Read aloud'));
  expect(heard()).toEqual([first]);
  await speak();
  expect(screen.queryByLabelText('Stop reading')).toBeNull();
  expect(screen.getByLabelText('Read aloud')).toBeTruthy();
  // after Check it reads the verdict
  await answer(true); await check();
  heard();
  await press(screen.getByLabelText('Read aloud'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toMatch(/^Correct, Asha\. /);
});

test('questions are read by themselves for everyone, until the setting turns that off', async () => {
  const { heard, start: begin, LEARNER } = require('./app');
  // a grown-up who turned it off: silent until asked
  await begin({ settings: { sound: true, readQuiz: false } });
  await openLesson('The basics'); await tab('Quiz'); await pass(1500);
  expect(heard().filter((t) => / A: /.test(t))).toEqual([]);
  // nothing chosen in Settings: every question is read, and the verdict after Check
  await begin({ settings: { sound: true } });
  await openLesson('The basics'); await tab('Quiz'); await pass(1500);
  expect(heard().filter((t) => / A: /.test(t)).length).toBe(1);
  const pick = await answer(true);
  expect(heard().pop()).toMatch(new RegExp(`^${'ABCD'[pick]}: `)); // the choice that was tapped is read out
  await check(); await pass(1500);
  expect(heard().join(' ')).toMatch(/Correct, Asha\./);
  await press(screen.getByText('Next question')); await pass(1500);
  expect(heard().filter((t) => / A: /.test(t)).length).toBe(1);
  // a child in class 2 hears them too, and can turn that off
  await begin({ learner: { ...LEARNER, grade: '2' }, settings: { sound: true } });
  await openLesson('What is AI'); await tab('Quiz'); await pass(1500);
  expect(heard().filter((t) => / A: /.test(t)).length).toBe(1);
  await begin({ learner: { ...LEARNER, grade: '2' }, settings: { sound: true, readQuiz: false } });
  await openLesson('What is AI'); await tab('Quiz'); await pass(1500);
  expect(heard().filter((t) => / A: /.test(t))).toEqual([]);
});

// Whether something is inside a part of the screen that scrolls.
function scrolls(element) { for (let e = element; e; e = e.parent) if (/ScrollView/.test(String(e.type))) return true; return false; }

test('Check and Next stay at the bottom of the screen, outside what scrolls', async () => {
  await toQuiz();
  expect(scrolls(screen.getByText('Question 1 of 6'))).toBe(true);
  expect(scrolls(screen.getByText('Check'))).toBe(false);
  await answer(true); await check();
  expect(scrolls(screen.getByText('Next question'))).toBe(false);
});

test('a bar shows how far the quiz is, and fills with every answer that is checked', async () => {
  await toQuiz();
  const bar = () => screen.getByRole('progressbar', { name: /^Quiz progress/ }).props;
  expect(bar().accessibilityLabel).toBe('Quiz progress: 0 of 6 answered');
  await answer(true);
  expect(bar().accessibilityValue).toMatchObject({ now: 0, max: 6 }); // choosing is not answering
  await check();
  expect(bar().accessibilityValue).toMatchObject({ now: 1, max: 6 });
  await press(screen.getByText('Next question'));
  await answer(false); await check();
  expect(bar().accessibilityLabel).toBe('Quiz progress: 2 of 6 answered');
});

test('every question offers four answers, A to D', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) {
    expect(screen.getAllByRole('radio').length).toBe(4);
    await answer(true); await check();
    if (i < 5) await press(screen.getByText('Next question'));
  }
});
