// The quiz: an answer is chosen, can be changed, and counts only when it is checked. What was missed
// comes once more at the end, and counts in full when it is right then.
import { screen } from '@testing-library/react-native';
import { LABS_DONE, onward, openLesson, option, pass, press, start, stored, tab } from './app';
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
  await start({ settings: { sound: false }, extra: LABS_DONE });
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
  expect(screen.getByText(/^✓ Correct\. \+10 points/)).toBeTruthy();
  expect(screen.getByText('Next question')).toBeTruthy();
  expect(stored('journey').points[Object.keys(stored('journey').points)[0]]).toBeGreaterThanOrEqual(10);
});

test('a wrong answer does not show the right one, and comes again at the end, where it counts in full', async () => {
  await toQuiz();
  await answer(false); await check();
  expect(screen.getByText(/^✕ Not quite\. You can try this one again at the end\./)).toBeTruthy();
  expect(screen.queryByText(/^✓ /)).toBeNull();
  await press(screen.getByText('Next question'));
  for (let i = 1; i < 6; i++) { await answer(true); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'Try the missed one again')); }
  const sum = () => Object.values(stored('journey').points).reduce((a, b) => a + b, 0), before = sum(), noted = stored('journey').missed;
  expect(screen.getByText('Another try: question 1 of 1')).toBeTruthy();
  expect(screen.getByText('Get it right now, and it counts in full.')).toBeTruthy();
  await answer(true); await check();
  expect(screen.getByText(/^✓ Correct this time\./)).toBeTruthy();
  expect(sum() - before).toBe(10);
  expect(stored('journey').missed).toEqual(noted); // it still comes back in the daily mix
  await press(screen.getByText('See my score'));
  await pass(3000);
  expect(screen.getByText('All correct, Asha')).toBeTruthy();
  expect(screen.getByLabelText('Your score: 6 of 6')).toBeTruthy(); // large, in the middle
  expect(screen.getByLabelText('3 of 3 stars')).toBeTruthy();
  expect(screen.getByText('+80 points')).toBeTruthy(); // six answers, and all of them right
  expect(sum() - before).toBe(30);
  expect(screen.getByText('You put 1 of 1 missed question right on another try. That counts in full.')).toBeTruthy();
  expect(stored('progress').basics).toEqual({ right: 6, of: 6 });
  // but it was not all right at the first try
  expect(screen.queryByText('All right at the very first try!')).toBeNull();
  expect(stored('journey').firsts).toEqual({ 'quiz basics': 0 });
  await onward();
  expect(screen.getByLabelText('Next lesson: AI around you')).toBeTruthy();
});

test('a missed question that comes back says so, on the screen and aloud, and other questions do not', async () => {
  const { heard } = require('./app');
  await toQuiz();
  for (let i = 0; i < 6; i++) { expect(screen.queryByTestId('retake')).toBeNull(); await answer(i > 1); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'Try the 2 missed ones again')); }
  for (let i = 0; i < 2; i++) {
    expect(screen.getByText('You missed this question before. Here it is again.')).toBeTruthy();
    if (i === 0) { heard(); await press(screen.getByLabelText('Read aloud')); expect(heard().filter((t) => t !== '(stopped)')[0]).toMatch(/^You missed this question before\. Here it is again\. .+ A: /); }
    await answer(true); await check(); await press(screen.getByText(i < 1 ? 'Next question' : 'See my score'));
  }
  await pass(3000);
  expect(screen.queryByTestId('retake')).toBeNull();
  // a new round is no retake
  await press((await option('Take the quiz again')));
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
  expect(screen.queryByTestId('retake')).toBeNull();
});

test('what is still missed can be tried again from the score, until everything is right', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) { await answer(i > 1); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'Try the 2 missed ones again')); }
  await answer(false); await check(); await press(screen.getByText('Next question'));
  await answer(true); await check(); await press(screen.getByText('See my score'));
  await pass(800);
  expect(screen.getByLabelText('Your score: 5 of 6')).toBeTruthy();
  expect(stored('progress').basics).toEqual({ right: 5, of: 6 });
  expect(screen.getByText('Try the missed one again now: you can still get full marks.')).toBeTruthy();
  expect(screen.getByText('Continue ›')).toBeTruthy(); // nobody has to
  await press(screen.getByText('Try the missed one again'));
  expect(screen.getByText('Another try: question 1 of 1')).toBeTruthy();
  await answer(true); await check(); await press(screen.getByText('See my score'));
  await pass(3000);
  expect(screen.getByLabelText('Your score: 6 of 6')).toBeTruthy();
  expect(screen.queryByText(/again now/)).toBeNull();
  expect(screen.getByText('+80 points')).toBeTruthy();
  expect(stored('progress').basics).toEqual({ right: 6, of: 6 });
  // a worse quiz after it leaves the best score as it is
  await press((await option('Take the quiz again')));
  await quizWith(2);
  expect(screen.getByLabelText('Your score: 2 of 6')).toBeTruthy();
  expect(stored('progress').basics).toEqual({ right: 6, of: 6 });
});

test('a quiz that is all right in its very first run is counted, with a badge, and a repeated one is not', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) { await answer(true); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'See my score')); }
  await pass(3000);
  expect(screen.getByText('All right at the very first try!')).toBeTruthy();
  expect(screen.getByText('That is your first one.')).toBeTruthy();
  expect(stored('journey')).toMatchObject({ firsts: { 'quiz basics': 1 }, row: { now: 1, best: 1 } });
  expect(stored('journey').earned.once1).toBeTruthy();
  await press((await option('Take the quiz again')));
  await quizWith(6);
  expect(screen.queryByText('All right at the very first try!')).toBeNull();
  expect(stored('journey').row).toEqual({ now: 1, best: 1 });
});

test('a quiz that is not passed says so, and can be taken again', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) { await answer(i > 2); await check(); await press(screen.getByText(i < 5 ? 'Next question' : /^Try the 3 missed ones again$/)); }
  for (let i = 0; i < 3; i++) { await answer(false); await check(); expect(screen.getByText(/The right answer is marked, with the reason/)).toBeTruthy(); await press(screen.getByText(i < 2 ? 'Next question' : 'See my score')); }
  await pass(3000);
  expect(screen.getByText('3 of 6 correct, Asha')).toBeTruthy();
  // three of six is one star, which is what the next lesson asks for unless Settings say more
  expect(screen.getByLabelText('1 of 3 stars')).toBeTruthy();
  // one star is drawn dull, with no light behind it, and the learner is asked to go again
  expect(screen.getAllByTestId('star-won').length).toBe(1);
  expect(screen.getAllByTestId('star-open').length).toBe(2);
  expect(screen.queryByTestId('star-glow')).toBeNull();
  expect(screen.getByText('One star. Take the lesson again, or try the quiz once more, to get more stars.')).toBeTruthy();
  // the score stands alone on its screen: what comes next is on the screen after it
  expect(screen.queryByText('Take the quiz again')).toBeNull();
  await onward();
  expect(screen.getByText('What comes next')).toBeTruthy();
  expect(screen.getByLabelText('Next lesson: AI around you')).toBeTruthy();
  expect((await option('Take the lesson again'))).toBeTruthy();
  await press((await option('Take the quiz again')));
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
});

// A whole quiz with so many right answers, where another try does not help either, to the result.
async function quizWith(right) {
  for (let i = 0; i < 6; i++) { await answer(i < right); await check(); await press(screen.getByText(/^Next question$|^See my score$|^Try the/)); }
  for (let i = right; i < 6; i++) { await answer(false); await check(); await press(screen.getByText(/^Next question$|^See my score$/)); }
  await pass(3000);
}

test('stars: none for a third right, and the next lesson stays shut until there is one', async () => {
  await start({ settings: { sound: false, stars: 1 }, extra: LABS_DONE });
  await openLesson('The basics');
  await tab('Quiz');
  await quizWith(2);
  expect(screen.getByLabelText('0 of 3 stars')).toBeTruthy();
  expect(screen.queryByTestId('star-won')).toBeNull();
  expect(screen.queryByText(/^One star\./)).toBeNull();
  await onward();
  expect(screen.queryByLabelText(/^Next lesson: /)).toBeNull();
  await onward();
  expect(screen.getByText(/^The next lesson opens with one star: more than a third right\./)).toBeTruthy();
  // the steps come in their order: the labs and the deep dive wait for the quiz, and the next lesson for both
  expect(screen.getByLabelText('Take the deep dive quiz. Opens when the quiz and the labs are done.').props.accessibilityState.disabled).toBe(true);
  expect(screen.getByLabelText('Go to the labs. Opens when the quiz has one star.').props.accessibilityState.disabled).toBe(true);
  expect(screen.getByLabelText('Next lesson. Opens when the quiz has one star.').props.accessibilityState.disabled).toBe(true);
  expect(screen.getByLabelText('Take the quiz again. It needs one star for the next lesson.')).toBeTruthy();
  await press(screen.getByText('‹ Back to my score'));
  expect(screen.getByLabelText('0 of 3 stars')).toBeTruthy();
  await press((await option('Take the quiz again')));
  await quizWith(5);
  expect(screen.getByLabelText('2 of 3 stars')).toBeTruthy();
  // two stars are drawn with a light behind each, weaker than the light of three
  expect(screen.getAllByTestId('star-won').length).toBe(2);
  const two = screen.getAllByTestId('star-glow');
  expect(two.length).toBe(2);
  expect(screen.getByText('Two stars. One more try can bring the third star.')).toBeTruthy();
  const strength = (glow) => { const o = [glow.props.style].flat(9).reduce((all, part) => ({ ...all, ...part }), {}); return { opacity: typeof o.opacity === 'number' ? o.opacity : o.opacity.__getValue(), width: o.width }; };
  const weak = strength(two[0]);
  await onward();
  expect(screen.getByLabelText('Next lesson: AI around you')).toBeTruthy();
  await press((await option('Take the quiz again')));
  await quizWith(6);
  expect(screen.getByLabelText('3 of 3 stars')).toBeTruthy();
  const three = screen.getAllByTestId('star-glow');
  expect(three.length).toBe(3);
  expect(strength(three[0]).width).toBeGreaterThan(weak.width);
  await pass(1100); // the light of three stars breathes, and at its fullest it is stronger than that of two
  expect(strength(screen.getAllByTestId('star-glow')[0]).opacity).toBeGreaterThan(weak.opacity);
  expect(screen.queryByText(/^(One|Two) stars?\./)).toBeNull();
});

test('stars: with two stars asked for in Settings, one star does not open the next lesson', async () => {
  await start({ settings: { sound: false, stars: 2 }, extra: LABS_DONE });
  await openLesson('The basics');
  await tab('Quiz');
  await quizWith(4);
  expect(screen.getByLabelText('1 of 3 stars')).toBeTruthy();
  await onward();
  expect(screen.queryByLabelText(/^Next lesson: /)).toBeNull();
  await onward();
  expect(screen.getByText(/^The next lesson opens with two stars: more than two thirds right\./)).toBeTruthy();
  await press((await option('Take the quiz again')));
  await quizWith(5);
  await onward();
  expect(screen.getByLabelText('Next lesson: AI around you')).toBeTruthy();
});

test('a perfect quiz opens the next lesson from its card', async () => {
  await toQuiz();
  for (let i = 0; i < 6; i++) { await answer(true); await check(); await press(screen.getByText(i < 5 ? 'Next question' : 'See my score')); }
  await pass(3000);
  expect(screen.getByText('All correct, Asha')).toBeTruthy();
  // the way on to the next lesson stays at the bottom, outside what scrolls
  expect(scrolls(screen.getByText('All correct, Asha'))).toBe(true);
  expect(scrolls(screen.getByText('Continue ›'))).toBe(false);
  await onward();
  expect(scrolls(screen.getByLabelText(/^Next lesson: /))).toBe(false);
  // with the quiz and a lab done, both are ticked, and the deep dive is open
  expect(screen.getByLabelText(/^Take the quiz again\. 3 of 3 stars so far\./)).toBeTruthy();
  expect(screen.getByLabelText(/^Go to the labs\. 3 of 3 labs passed\.$/)).toBeTruthy();
  expect(screen.getByLabelText('Take the deep dive quiz. Harder questions, double points.').props.accessibilityState.disabled).toBe(false);
  expect(stored('progress').basics).toEqual({ right: 6, of: 6 });
  await press(screen.getByLabelText('Next lesson: AI around you'));
  await pass(600);
  expect(screen.getByText('AI around you')).toBeTruthy();
});

test('one speaker button: it reads the question and its lettered answers, and a press while he reads stops him', async () => {
  await toQuiz(); // the voice is off for the lessons, and the button still works
  const { heard, speak } = require('./app');
  heard();
  // silent: a plain speaker, and there is no second button
  expect(screen.getByTestId('read-idle')).toBeTruthy();
  expect(screen.queryByText('Stop reading')).toBeNull();
  await press(screen.getByLabelText('Read aloud'));
  const [first] = heard().filter((t) => t !== '(stopped)');
  expect(first).toMatch(/\? A: .+ B: .+ C: /);
  // while he reads, the same button shows that, and a press stops him
  expect(screen.getByTestId('read-speaking')).toBeTruthy();
  expect(screen.queryByLabelText('Read aloud')).toBeNull();
  await press(screen.getByLabelText(/^Reading aloud\. Stop/));
  expect(heard()).toEqual(['(stopped)']);
  expect(screen.getByTestId('read-off')).toBeTruthy();
  expect(stored('settings').readQuiz).toBe(false);
  await pass(5000);
  expect(heard()).toEqual([]); // and he stays quiet
  // a press on the crossed-out speaker turns it on again and reads this question
  await press(screen.getByLabelText(/^Read aloud is off for all questions\. Turn it on/));
  expect(heard()).toEqual([first]);
  expect(stored('settings').readQuiz).toBe(true);
  // read to its end: the plain speaker again
  await speak();
  expect(screen.getByTestId('read-idle')).toBeTruthy();
  // after Check it reads the verdict
  await answer(true); await check();
  heard();
  await press(screen.getByLabelText('Read aloud'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toMatch(/^Correct\. /); // without the name: it would be said for every answer
});

test('stopping him in the middle of a quiz stops read aloud for all the questions that follow, until it is turned on again', async () => {
  const { heard, start: begin } = require('./app');
  await begin({ settings: { sound: true } });
  await openLesson('The basics'); await tab('Quiz'); await pass(1500);
  // the first question is read by itself, and the button shows that he is reading
  expect(heard().filter((t) => / A: /.test(t)).length).toBe(1);
  expect(screen.getByTestId('read-speaking')).toBeTruthy();
  await press(screen.getByTestId('read-speaking'));
  expect(screen.getByTestId('read-off')).toBeTruthy();
  heard();
  // the verdict and the next questions are not read: nobody has to stop him again each time
  await answer(true); await check(); await pass(1500);
  await press(screen.getByText('Next question')); await pass(1500);
  expect(screen.getByText('Question 2 of 6')).toBeTruthy();
  expect(heard().filter((t) => / A: |Correct\./.test(t))).toEqual([]);
  expect(screen.getByTestId('read-off')).toBeTruthy();
  // turned on again in the middle of the quiz: this question is read, and the next one by itself
  await press(screen.getByTestId('read-off'));
  expect(heard().filter((t) => / A: /.test(t)).length).toBe(1);
  await answer(true); await check(); await pass(1500);
  await press(screen.getByText('Next question')); await pass(1500);
  expect(heard().filter((t) => / A: /.test(t)).length).toBe(1);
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
  expect(heard().join(' ')).toMatch(/Correct\. /);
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

test('the challenge quiz: open with one star, harder questions, double points, and a score of its own', async () => {
  const { CHALLENGE } = require('../challenge');
  await start({ settings: { sound: false, stars: 1 }, extra: LABS_DONE });
  await openLesson('The basics');
  await tab('Quiz');
  await quizWith(4);
  const before = stored('journey').points, total = (points) => Object.values(points).reduce((a, b) => a + b, 0);
  await press((await option('Take the deep dive quiz')));
  expect(screen.getByText('Deep dive question 1 of 5')).toBeTruthy();
  // its questions are those of challenge.js, with four answers each
  const asks = CHALLENGE.basics.map((q) => q.ask);
  for (let i = 0; i < 5; i++) {
    const ask = screen.getAllByRole('header').map(textOf).find((t) => asks.includes(t)), question = CHALLENGE.basics.find((q) => q.ask === ask), radios = screen.getAllByRole('radio');
    expect(radios.length).toBe(4);
    const good = radios.findIndex((r) => question.options.some((o) => o.right && textOf(r).includes(o.text)));
    await press(radios[i < 4 ? good : (good + 1) % 4]); // four right, the last one wrong
    await check();
    await press(screen.getByText(/^Next question$|^See my score$|^Try the/));
  }
  const lastAsk = screen.getAllByRole('header').map(textOf).find((t) => asks.includes(t)), lastOne = CHALLENGE.basics.find((q) => q.ask === lastAsk);
  await press(screen.getAllByRole('radio').find((r) => !lastOne.options.some((o) => o.right && textOf(r).includes(o.text)))); await check(); await press(screen.getByText(/^See my score$/));
  await pass(3000);
  expect(screen.getByText('Deep dive quiz')).toBeTruthy();
  expect(screen.getByText('4 of 5 correct, Asha')).toBeTruthy();
  // double points: 20 for each of the four right answers
  expect(total(stored('journey').points) - total(before)).toBe(80);
  // a score of its own, and the day is noted
  expect(stored('challenges').best.basics).toEqual({ right: 4, of: 5 });
  expect(Object.values(stored('challenges').days)).toEqual([1]);
  // nothing about the lesson's own quiz has changed
  expect(stored('progress').basics).toEqual({ right: 4, of: 6 });
  expect(stored('quizzes').basics).toMatchObject({ right: 4, of: 6 });
  expect(stored('journey').missed.every((m) => !m.lesson.endsWith('!'))).toBe(true); // and it is not asked again in the daily mix
  // the first challenge passed brings a badge
  expect(stored('journey').earned.challenge1).toBeTruthy();
  // back to the lesson's quiz, where the challenge is offered with its best score
  await press((await option('Back to the lesson quiz')));
  expect(screen.getByText('Question 1 of 6')).toBeTruthy();
  expect(screen.getByLabelText(/^Deep dive quiz: best 4 of 5\./)).toBeTruthy();
});

test('after a quiz with its stars, a lesson whose labs are not done sends the learner to the labs', async () => {
  await start({ settings: { sound: false, stars: 1 } });
  await openLesson('The basics');
  await tab('Quiz');
  await quizWith(6);
  expect(screen.getByLabelText('3 of 3 stars')).toBeTruthy();
  await onward();
  expect(screen.getByText('Now the lab: the next lesson opens when one lab of this lesson has two stars.')).toBeTruthy();
  await onward();
  expect(screen.queryByLabelText(/^Next lesson: /)).toBeNull();
  await press((await option('Go to the labs')));
  await pass(400);
  expect(screen.getByText('Is it AI, and how does it learn?')).toBeTruthy();
});

test('the speed button next to the speaker changes how fast he reads, and begins again at the new speed', async () => {
  await toQuiz();
  const { heard } = require('./app');
  expect(screen.getByLabelText('Reading speed: 1×. Change it')).toBeTruthy();
  await press(screen.getByTestId('read-speed'));
  expect(stored('settings').rate).toBe('faster');
  expect(screen.getByLabelText('Reading speed: 1.25×. Change it')).toBeTruthy();
  // while he reads, a change of speed begins the question again
  heard();
  await press(screen.getByTestId('read-idle'));
  const [first] = heard().filter((t) => t !== '(stopped)');
  await press(screen.getByTestId('read-speed'));
  expect(stored('settings').rate).toBe('quick');
  expect(heard()).toEqual(['(stopped)', first]);
  expect(screen.getByTestId('read-speaking')).toBeTruthy();
});
