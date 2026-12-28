// The Lab tab of a lesson: several labs, each done by hand and scored by its accuracy.
import { screen } from '@testing-library/react-native';
import { LEARNER, back, cardOf, openLesson, pass, press, start, stored, tab } from './app';
import { LABS } from '../labs';

afterEach(() => { jest.useRealTimers(); });

const lab = (lesson, k) => LABS[lesson].tasks[k];
const toLabs = async (lesson, more = {}) => {
  await start({ settings: { sound: false, stars: 0 }, ...more });
  await openLesson(lesson);
  await tab('Lab');
};
// Answers the card that is shown, rightly or not. The card is found by its text, as a learner reads it.
async function answerCard(task, right) {
  const card = task.cards.find((c) => screen.queryByText(c.text));
  const bin = right ? card.bin : (card.bin + 1) % task.bins.length;
  await press(screen.getByRole('radio', { name: new RegExp(`^[A-H]: ${task.bins[bin]}$`) }));
  return card;
}

// Does to a table what each row needs: corrects the value that is wrong, or removes the row. `skip` leaves rows out.
async function clean(table, skip = []) {
  for (let r = 0; r < table.cards.length; r++) {
    const card = table.cards[r];
    if (card.bin === 0 || skip.includes(r)) continue;
    const col = card.bin === 1 ? card.at : 0;
    await press(screen.getByLabelText(`Row ${r + 1}, ${table.columns[col]}: ${card.cells[col] === '' ? 'empty' : card.cells[col]}`));
    await press(screen.getByText(card.bin === 1 ? 'Correct this value' : 'Remove the row'));
  }
}

test('a table is cleaned by hand: find what is wrong, correct or remove it, and see what a model makes of the table', async () => {
  await toLabs('Cleaning data');
  expect(screen.getByText('Clean a dataset')).toBeTruthy();
  expect(screen.getByText(/0 of 4 passed\.$/)).toBeTruthy();
  expect(screen.getAllByText('Not tried yet').length).toBe(3);
  // the advanced lab waits for the regular ones
  expect(screen.getByLabelText(/^Advanced lab: Weather records\..*Locked\. Opens when the regular labs of this lesson are passed$/).props.accessibilityState.disabled).toBe(true);
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\. Clean the table by hand, 9 rows\. Not tried yet$/));
  const table = lab('cleaning', 0), before = stored('journey');
  expect(screen.getByText('Lab 1 of 4: Pupils of a class')).toBeTruthy();
  // nothing says which rows are wrong: there are no answers to pick from
  expect(screen.queryAllByRole('radio').length).toBe(0);
  expect(screen.getByText(/Tap a value that looks wrong\..*Nothing changed yet\.$/)).toBeTruthy();
  // a value is tapped, and then it is said what to do with it
  await press(screen.getByLabelText('Row 2, Height (cm): 1.50'));
  expect(screen.getByText('Row 2, Height (cm): 1.50')).toBeTruthy();
  await press(screen.getByText('Correct this value'));
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy(); // the right value stands there now
  expect(screen.getByText(/1 row changed\.$/)).toBeTruthy();
  // a row is removed, and that can be undone
  await press(screen.getByLabelText('Row 1, Name: Asha'));
  await press(screen.getByText('Remove the row'));
  expect(screen.getByLabelText('Row 1, Name: Asha, row removed')).toBeTruthy();
  await press(screen.getByLabelText('Row 1, Name: Asha, row removed'));
  await press(screen.getByText('Undo'));
  expect(screen.getByLabelText('Row 1, Name: Asha')).toBeTruthy();
  await clean(table, [1]);
  await press(screen.getByText('The table is clean: train on it'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 6 of 6 right')).toBeTruthy();
  expect(screen.getByLabelText('3 of 3 stars')).toBeTruthy(); // drawn, as after a quiz
  expect(screen.getByText('+24 points')).toBeTruthy();
  // what came of it is worked out: a line fitted to the table before and after
  expect(screen.getByText(/^A line fitted to the table as it was is off by \d+ cm on average\. Fitted to your table, it is off by \d cm\.$/)).toBeTruthy();
  for (const card of table.cards.filter((c) => c.bin !== 0)) expect(screen.getByText(new RegExp(card.why.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '$'))).toBeTruthy();
  expect(stored('labs').best['cleaning:0']).toEqual({ right: 6, of: 6 });
  await pass(500);
  const points = (j) => Object.values(j.points).reduce((a, b) => a + b, 0);
  expect(points(stored('journey')) - points(before)).toBe(24);
  expect(stored('journey').earned.lab1).toBeTruthy(); // the first lab passed brings the first lab badge
  // the way goes on to the next lab at once
  await press(screen.getByText('Next lab ›'));
  expect(screen.getByText('Lab 2 of 4: Fruit photos with labels')).toBeTruthy();
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  expect(screen.getByLabelText(/^Lab 1: Pupils of a class\..* Best accuracy 100 percent, 3 of 3 stars, passed$/)).toBeTruthy();
  expect(screen.getByText(/1 of 4 passed\.$/)).toBeTruthy();
  // and the card of the lesson says how its labs stand
  await back();
  expect((await cardOf(/^Cleaning data\./)).props.accessibilityLabel).toMatch(/Labs passed: 1 of 4\./);
});

test('a table cleaned badly says row by row what was missed and what was spoiled', async () => {
  await toLabs('Cleaning data');
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\./));
  // a good row removed, a row that could be corrected removed, and the rest left as it is
  await press(screen.getByLabelText('Row 1, Name: Asha'));
  await press(screen.getByText('Remove the row'));
  await press(screen.getByLabelText('Row 2, Name: Ravi'));
  await press(screen.getByText('Remove the row'));
  await press(screen.getByText('The table is clean: train on it'));
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 6 right')).toBeTruthy();
  expect(screen.getByText(/Row 1 was fine\./)).toBeTruthy();
  expect(screen.getByText(/Row 2: this could be corrected\./)).toBeTruthy();
  expect(screen.getByText(/Row 3: missed\./)).toBeTruthy();
  // run again: the table is as it was
  await press(screen.getByText('Run this lab again'));
  expect(screen.getByLabelText('Row 1, Name: Asha')).toBeTruthy();
  expect(screen.getByText(/Nothing changed yet\.$/)).toBeTruthy();
});

test('a line is moved between two groups of dots, and then tried on dots it has not seen', async () => {
  const { fireEvent } = require('@testing-library/react-native');
  const { START, TILTS, HEIGHTS, heightOf, lineRight, tiltOf } = require('../core/handsOn');
  await toLabs('The basics');
  await press(screen.getByLabelText(/^Lab 1: Teach it to tell ripe from unripe\. Move the line, 14 dots\./));
  const task = lab('basics', 0), move = async (label, by) => { for (let k = 0; k < Math.abs(by); k++) await fireEvent(screen.getByLabelText(label), 'accessibilityAction', { nativeEvent: { actionName: by > 0 ? 'increment' : 'decrement' } }); };
  // as it lies, the line is poor, and the count says so while it is moved
  const poor = lineRight(task.train, tiltOf(START.tilt), heightOf(START.height));
  expect(screen.getByText(`${poor} of 14 dots are on the right side`)).toBeTruthy();
  // the best line the sliders allow
  let best = 0, at = null;
  for (let t = 0; t < TILTS; t++) for (let h = 0; h < HEIGHTS; h++) { const got = lineRight(task.train, tiltOf(t), heightOf(h)); if (got > best) { best = got; at = [t, h]; } }
  await move('Tilt of the line', at[0] - START.tilt);
  await move('Height of the line', at[1] - START.height);
  expect(screen.getByText(`${best} of 14 dots are on the right side`)).toBeTruthy();
  await press(screen.getByText('Try it on new dots'));
  const got = lineRight(task.test, tiltOf(at[0]), heightOf(at[1]));
  expect(screen.getByLabelText(`Accuracy: ${Math.floor((100 * got) / 10)} percent. ${got} of 10 right`)).toBeTruthy();
  expect(screen.getByText(`Your line had ${best} of 14 of the dots it was set on at the right side, and ${got} of 10 of the new ones.`)).toBeTruthy();
  expect(screen.getByText(task.why)).toBeTruthy();
  expect(stored('labs').best['basics:0']).toEqual({ right: got, of: 10 });
});

test('a learning rate is set by hand: too small crawls, too large explodes, and the right one arrives', async () => {
  const { fireEvent } = require('@testing-library/react-native');
  await toLabs('Numbers you need');
  await press(screen.getByLabelText(/^Lab 1: Set the learning rate\. Set it by hand, 20 steps\./));
  const step = async (by) => { for (let k = 0; k < Math.abs(by); k++) await fireEvent(screen.getByLabelText('Learning rate'), 'accessibilityAction', { nativeEvent: { actionName: by > 0 ? 'increment' : 'decrement' } }); };
  // it begins with a small rate, which does not get there
  expect(screen.getByText('Learning rate: 0.05')).toBeTruthy();
  expect(screen.getByTestId('tune-last').props.children.join('')).toMatch(/^Loss after 20 steps: 0\.\d+$/);
  // far too large: the loss grows
  await step(14);
  expect(screen.getByText('Learning rate: 1.1')).toBeTruthy();
  expect(screen.getByText('Loss after 20 steps: more than 999')).toBeTruthy();
  await press(screen.getByText('Train with this rate'));
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 10 right')).toBeTruthy();
  expect(screen.getByText('With a rate of 1.1 the loss grew with every step: the steps were too large.')).toBeTruthy();
  // again, with the rate that lands at once
  await press(screen.getByText('Run this lab again'));
  await step(6);
  expect(screen.getByText('Learning rate: 0.5')).toBeTruthy();
  await press(screen.getByText('Train with this rate'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  expect(screen.getByText('With a rate of 0.5 the loss was under 0.01 after 1 step.')).toBeTruthy();
  expect(stored('labs').best['numbers:0']).toEqual({ right: 10, of: 10 });
  // and a small one that is still on its way after twenty steps
  await press(screen.getByText('Run this lab again'));
  await press(screen.getByText('Train with this rate'));
  expect(screen.getByText(/^With a rate of 0\.05 the loss was still \d+\.\d\d after 20 steps\.$/)).toBeTruthy();
  expect(stored('labs').best['numbers:0']).toEqual({ right: 10, of: 10 }); // the better run stays
});

test('a wrong decision is told with the right bin and its reason, only the first answer counts, and the better run stays', async () => {
  await toLabs('Rules or learning?');
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  const task = lab('rules', 1);
  for (let k = 0; k < task.cards.length; k++) {
    const card = await answerCard(task, k >= 4); // the first four wrongly
    if (k < 4) {
      expect(screen.getByText(`✕ Not quite. It belongs in: ${task.bins[card.bin]}`)).toBeTruthy();
      expect(screen.getByText(card.why)).toBeTruthy();
      // a second press changes nothing
      await press(screen.getByRole('radio', { name: new RegExp(`^[A-H]: ${task.bins[card.bin]}, right$`) }));
    }
    await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy'));
  }
  expect(screen.getByLabelText('Accuracy: 60 percent. 6 of 10 right')).toBeTruthy();
  expect(screen.getByText(/Still underfitting/)).toBeTruthy();
  expect(screen.getByText(/A lab is passed with two stars: more than two thirds right\./)).toBeTruthy();
  expect(stored('labs').best['rules:1']).toEqual({ right: 6, of: 10 });
  // once more, all right: it pays nothing more today, and the better run stays
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  expect(screen.queryByText(/^\+\d+ points$/)).toBeNull();
  expect(stored('labs').best['rules:1']).toEqual({ right: 10, of: 10 });
  // a worse run after it does not take that away
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, false); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 10 right')).toBeTruthy();
  expect(screen.getByText(/Your best run of this lab: 100%\. It is passed\./)).toBeTruthy();
  expect(stored('labs').best['rules:1']).toEqual({ right: 10, of: 10 });
});

test('an order lab asks for what comes next, and "All labs" leaves a run', async () => {
  await toLabs('From idea to working model');
  await press(screen.getByLabelText(/^Lab 1: From idea to working model\. Put in order, 8 steps\./));
  const task = lab('project', 0);
  for (let k = 0; k < task.steps.length; k++) {
    expect(screen.getByText(`Step ${k + 1} of ${task.steps.length}`)).toBeTruthy();
    if (k === 0) {
      // a wrong step first
      await press(screen.getByRole('radio', { name: new RegExp(`^[A-H]: ${task.steps[3]}$`) }));
      expect(screen.getByText(`✕ Not yet. Next comes: ${task.steps[0]}`)).toBeTruthy();
    } else await press(screen.getByRole('radio', { name: new RegExp(`^[A-H]: ${task.steps[k]}$`) }));
    await press(screen.getByText(k < task.steps.length - 1 ? 'Next ›' : 'See my accuracy'));
  }
  expect(screen.getByLabelText('Accuracy: 87 percent. 7 of 8 right')).toBeTruthy();
  expect(screen.getByText(task.why)).toBeTruthy();
  await press(screen.getByText('Next lab ›'));
  // a run that is left in the middle counts for nothing
  expect(screen.getByText('Lab 2 of 3: Sound step or mistake?')).toBeTruthy();
  await answerCard(lab('project', 1), true);
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  expect(stored('labs').best['project:1']).toBeUndefined();
  expect(screen.getByText(/1 of 3 passed\.$/)).toBeTruthy();
});

test('the labs have their own badges, and the youngest classes have no Lab tab', async () => {
  const full = { right: 9, of: 9 }, best = Object.fromEntries(['basics:0', 'basics:1', 'around:0', 'around:1', 'rules:0'].map((id) => [id, full]));
  await start({ settings: { sound: false, stars: 0 }, extra: { 'ai-tutor:labs': { best } } });
  await pass(2000);
  expect(Object.keys(stored('journey').earned)).toEqual(expect.arrayContaining(['lab1', 'lab5', 'labSharp']));
  expect(stored('journey').earned.labAll).toBeUndefined();
  await start({ learner: { ...LEARNER, grade: '1' }, settings: { sound: false, stars: 0 } });
  await press((await screen.findAllByRole('button')).find((b) => /story|lesson/i.test(b.props.accessibilityLabel || '') && !/Locked/.test(b.props.accessibilityLabel || '')));
  await pass(600);
  expect(screen.queryByRole('tab', { name: 'Lab' })).toBeNull();
});

test('an advanced lab opens after the regular labs, is marked as such and pays double', async () => {
  const full = { right: 8, of: 8 };
  await toLabs('Cleaning data', { extra: { 'ai-tutor:labs': { best: { 'cleaning:0': full, 'cleaning:1': full, 'cleaning:2': full } } } });
  await press(screen.getByLabelText(/^Advanced lab: Weather records\. Clean the table by hand, 10 rows, double points\. Not tried yet$/));
  const table = lab('cleaning', 3);
  expect(table.hard).toBe(true);
  expect(screen.getByText('Advanced lab: Weather records')).toBeTruthy();
  await clean(table, [1]); // one of its seven faults is left in
  await press(screen.getByText('The table is clean: train on it'));
  expect(screen.getByLabelText('Accuracy: 85 percent. 6 of 7 right')).toBeTruthy();
  expect(screen.getByText('+48 points')).toBeTruthy(); // 6 right, 4 points each, doubled
  expect(screen.getByLabelText('2 of 3 stars')).toBeTruthy();
  await pass(500);
  expect(Object.keys(stored('journey').earned)).toEqual(expect.arrayContaining(['labLeap']));
});

test('the next lesson waits for two stars in a lab: the quiz says so and leads to the labs, and the home screen too', async () => {
  // the quiz of the first lesson has its stars, its labs are not done
  await start({ settings: { sound: false, stars: 1 }, extra: { 'ai-tutor:progress': { basics: { right: 6, of: 6 } } } });
  expect((await cardOf(/^The basics\./)).props.accessibilityLabel).toMatch(/3 of 3 stars, quiz 6 of 6, needs 2 stars in a lab\.$/);
  const second = await cardOf(/^Data and datasets\./);
  expect(second.props.accessibilityLabel).toMatch(/Locked: needs 2 stars in a lab of "The basics"\.$/);
  expect(second.props.accessibilityState.disabled).toBe(true);
  // one star in a lab is not enough, two are
  await openLesson('The basics');
  await tab('Lab');
  await press(screen.getByLabelText(/^Lab 2: Learned or programmed\?/));
  const task = lab('basics', 1);
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, k < 4); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 50 percent. 4 of 8 right')).toBeTruthy();
  expect(screen.getByLabelText('1 of 3 stars')).toBeTruthy();
  await back();
  expect((await cardOf(/^Data and datasets\./)).props.accessibilityState.disabled).toBe(true);
  await openLesson('The basics');
  await tab('Lab');
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, k < 6); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('2 of 3 stars')).toBeTruthy();
  await back();
  expect((await cardOf(/^The basics\./)).props.accessibilityLabel).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\. Labs passed: 1 of 3\.$/);
  expect((await cardOf(/^Data and datasets\./)).props.accessibilityState.disabled).toBe(false);
});


test('a lab is read aloud like a quiz: the task and its lettered choices, then the verdict and its reason', async () => {
  const { heard } = require('./app');
  await start({ settings: { sound: true, effects: 'off', stars: 0 } });
  await openLesson('Rules or learning?');
  await tab('Lab');
  heard();
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  await pass(600);
  const task = lab('rules', 1), card = task.cards.find((c) => screen.queryByText(c.text));
  // the same speaker and speed buttons as in a quiz
  expect(screen.getByTestId('read-speaking')).toBeTruthy();
  expect(screen.getByTestId('read-speed')).toBeTruthy();
  const first = heard().filter((t) => t !== '(stopped)').pop();
  expect(first).toContain(task.ask);
  expect(first).toContain(card.text);
  expect(first).toContain(`A: ${task.bins[0]}. B: ${task.bins[1]}.`);
  // the choices carry their letters
  await press(screen.getByRole('radio', { name: `B: ${task.bins[1]}` }));
  await pass(800);
  const verdict = heard().filter((t) => t !== '(stopped)').pop();
  expect(verdict).toMatch(card.bin === 1 ? /^Right\. / : /^Not quite\. It belongs in: /);
  expect(verdict).toContain(card.why);
  // stopping him here holds for the rest of the lab, as in a quiz
  await press(screen.getByText('Next ›'));
  await pass(600);
  await press(screen.getByTestId('read-speaking'));
  expect(stored('settings').readQuiz).toBe(false);
  heard();
  await press(screen.getByRole('radio', { name: `A: ${task.bins[0]}` }));
  await press(screen.getByText('Next ›'));
  await pass(1500);
  expect(heard().filter((t) => t !== '(stopped)')).toEqual([]);
  expect(screen.getByTestId('read-off')).toBeTruthy();
});

test('when the last lab of a lesson is passed, the result leads on to the next lesson or back to the lessons', async () => {
  const full = { right: 8, of: 8 };
  await toLabs('The basics', { extra: { 'ai-tutor:progress': { basics: { right: 6, of: 6 } }, 'ai-tutor:labs': { best: { 'basics:0': full, 'basics:2': full } } } });
  await press(screen.getByLabelText(/^Lab 2: Learned or programmed\?/));
  const task = lab('basics', 1);
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 100 percent. 8 of 8 right')).toBeTruthy();
  // all its labs are passed now: no more "Next lab", the way goes on from here
  expect(screen.queryByText('Next lab ›')).toBeNull();
  expect(screen.getByText('Back to the lessons')).toBeTruthy();
  await press(screen.getByText('Next lesson: Data and datasets ›'));
  await pass(600);
  expect(screen.getByText('Data and datasets')).toBeTruthy();
  expect(screen.queryByLabelText('Accuracy: 100 percent. 8 of 8 right')).toBeNull();
});

test('"Back to the lessons" closes the lesson from the result of its last lab, and an advanced lab is offered there', async () => {
  const full = { right: 8, of: 8 };
  await toLabs('Cleaning data', { extra: { 'ai-tutor:progress': { cleaning: { right: 6, of: 6 } }, 'ai-tutor:labs': { best: { 'cleaning:0': full, 'cleaning:1': full } } } });
  await press(screen.getByLabelText(/^Lab 3: Before you train/));
  const task = lab('cleaning', 2);
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  // the regular labs are done: the advanced one opens, and is offered beside the way on
  expect(screen.getByText('Advanced lab ›')).toBeTruthy();
  expect(screen.getByText(/^Next lesson: .+ ›$/)).toBeTruthy();
  await press(screen.getByText('Back to the lessons'));
  await pass(600);
  expect(screen.queryByLabelText('Back to lessons')).toBeNull(); // the lesson is closed: the home screen again
  expect(screen.getByText('Settings')).toBeTruthy();
});

test('while a regular lab is still to pass, the result leads to that lab, also when it comes before this one', async () => {
  const full = { right: 8, of: 8 };
  await toLabs('The basics', { extra: { 'ai-tutor:labs': { best: { 'basics:1': full } } } });
  await press(screen.getByLabelText(/^Lab 3: Three ways to learn/));
  const task = lab('basics', 2);
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.queryByText(/^Next lesson: /)).toBeNull();
  await press(screen.getByText('Next lab ›'));
  expect(screen.getByText('Lab 1 of 3: Teach it to tell ripe from unripe')).toBeTruthy(); // the one that is left
});
