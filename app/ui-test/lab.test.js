// The Lab tab of a lesson: several labs, each done by hand and scored by its accuracy.
import { fireEvent, screen } from '@testing-library/react-native';
import { LEARNER, back, cardOf, heard, openLesson, pass, press, start, stored, tab, textOf } from './app';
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

// Writes a value into the text field for the value that is picked, and saves it.
async function write(value) {
  await press(screen.getByText('Correct this value'));
  await fireEvent.changeText(screen.getByPlaceholderText('Write the right value'), value);
  await press(screen.getByText('Save'));
}
// Does to a table what each row needs: corrects the value that is wrong, or removes the row. `skip` leaves rows out.
async function clean(table, skip = []) {
  for (let r = 0; r < table.cards.length; r++) {
    const card = table.cards[r];
    if (card.bin === 0 || skip.includes(r)) continue;
    const col = card.bin === 1 ? card.at : 0;
    await press(screen.getByLabelText(`Row ${r + 1}, ${table.columns[col]}: ${card.cells[col] === '' ? 'empty' : `${card.cells[col]}${card.unit && card.at === col ? ` (${card.unit})` : ''}`}`));
    if (card.bin === 1) await write(card.to); else await press(screen.getByText('Remove the row'));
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
  // everything that is needed is said before, not only in the result: the unit, and what else is known
  expect(screen.getByText('Good to know')).toBeTruthy();
  for (const fact of lab('cleaning', 0).facts) expect(screen.getByText(fact)).toBeTruthy();
  expect(screen.getByText('1.50 (m)')).toBeTruthy();
  await press(screen.getByLabelText('Row 2, Height (cm): 1.50 (m)'));
  expect(screen.getByText('Row 2, Height (cm): 1.50 (m)')).toBeTruthy();
  await press(screen.getByText('Correct this value'));
  // a text field with the keyboard for numbers, holding what stands there now. Nothing is filled in for the learner
  const field = screen.getByLabelText('New value for Row 2, Height (cm)');
  expect(field.props).toMatchObject({ value: '1.50', autoFocus: true, keyboardType: 'numeric' });
  await press(screen.getByText('Cancel'));
  expect(screen.getByLabelText('Row 2, Height (cm): 1.50 (m)')).toBeTruthy();
  // what is written stands in the table, right or wrong
  await write('15');
  expect(screen.getByLabelText('Row 2, Height (cm): 15, corrected')).toBeTruthy();
  await press(screen.getByLabelText('Row 2, Height (cm): 15, corrected'));
  await write('150 ');
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy();
  // the same value as before is no change
  await press(screen.getByLabelText('Row 1, Sex: girl'));
  await press(screen.getByText('Correct this value'));
  expect(screen.getByLabelText('New value for Row 1, Sex').props.keyboardType).toBe('default');
  await press(screen.getByText('Save'));
  expect(screen.getByLabelText('Row 1, Sex: girl')).toBeTruthy();
  expect(screen.getByText(/1 row changed\.$/)).toBeTruthy();
  // a row is removed, and that can be undone
  await press(screen.getByLabelText('Row 1, Name: Asha'));
  await press(screen.getByText('Remove the row'));
  expect(screen.getByLabelText('Row 1, Name: Asha, row removed')).toBeTruthy();
  await press(screen.getByLabelText('Row 1, Name: Asha, row removed'));
  await press(screen.getByText('Bring the row back'));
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
  expect(screen.getByText(/Row 1 \(Asha\) was fine\./)).toBeTruthy();
  expect(screen.getByText(/Row 2 \(Ravi, Height \(cm\): 1\.50 \(m\)\): this could be corrected\./)).toBeTruthy();
  expect(screen.getByText(/Row 3 \(Meena\): missed\./)).toBeTruthy();
  // run again: the table is as it was
  await press(screen.getByText('Run this lab again'));
  await press(screen.getByLabelText('Start over'));
  expect(screen.getByLabelText('Row 1, Name: Asha')).toBeTruthy();
  expect(screen.getByText(/Nothing changed yet\.$/)).toBeTruthy();
});

test('a line is moved between two groups of dots, and then tried on dots it has not seen', async () => {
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
  await press(screen.getByLabelText('Start over'));
  await step(6);
  expect(screen.getByText('Learning rate: 0.5')).toBeTruthy();
  await press(screen.getByText('Train with this rate'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  expect(screen.getByText('With a rate of 0.5 the loss was under 0.01 after 1 step.')).toBeTruthy();
  expect(stored('labs').best['numbers:0']).toEqual({ right: 10, of: 10 });
  // and a small one that is still on its way after twenty steps
  await press(screen.getByText('Run this lab again'));
  await press(screen.getByLabelText('Start over'));
  await press(screen.getByText('Train with this rate'));
  expect(screen.getByText(/^With a rate of 0\.05 the loss was still \d+\.\d\d after 20 steps\.$/)).toBeTruthy();
  expect(stored('labs').best['numbers:0']).toEqual({ right: 10, of: 10 }); // the better run stays
});

test('a wrong decision is told with the right bin and its reason, an answer stands, and the better run stays', async () => {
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
  // what was missed is listed with its reason, and what was right is not
  expect(screen.getByText('What you missed')).toBeTruthy();
  expect(task.cards.filter((card) => screen.queryByText(new RegExp(`${card.why.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`))).length).toBe(4);
  expect(screen.getByText(/A lab is passed with two stars: more than two thirds right\./)).toBeTruthy();
  expect(stored('labs').best['rules:1']).toEqual({ right: 6, of: 10 });
  expect(screen.getByText('+24 points')).toBeTruthy();
  // once more, all right on the same day: it pays what was missing, and the better run stays
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  expect(screen.getByText('+16 points')).toBeTruthy();
  expect(stored('labs').best['rules:1']).toEqual({ right: 10, of: 10 });
  // a worse run after it does not take that away, and brings nothing
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, false); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 10 right')).toBeTruthy();
  expect(screen.getByText(/Your best run of this lab: 100%\. It is passed\./)).toBeTruthy();
  expect(screen.queryByText(/^\+\d+ points$/)).toBeNull();
  expect(stored('labs').best['rules:1']).toEqual({ right: 10, of: 10 });
});

// The steps of an order lab as they lie, by their labels.
const lying = (task) => task.steps.map((name) => ({ name, at: Number(screen.getByLabelText(new RegExp(`^Place \\d+ of ${task.steps.length}: ${name}$`)).props.accessibilityLabel.match(/\d+/)[0]) })).sort((a, b) => a.at - b.at).map((s) => s.name);
const stepOf = (task, name) => screen.getByLabelText(new RegExp(`^Place \\d+ of ${task.steps.length}: ${name}$`));
// Drags a step by so many places, as a finger does: down, along and up again.
async function drag(task, name, by, { leave = false } = {}) {
  let time = 1000, y = 300;
  const touch = (pageY) => { time += 30; const point = { identifier: 0, target: 1, pageX: 100, pageY, locationX: 50, locationY: 20, timestamp: time }; return { nativeEvent: { ...point, touches: [point], changedTouches: [point] }, touchHistory: { numberActiveTouches: 1, indexOfSingleActiveTouch: 0, mostRecentTimeStamp: time, touchBank: [{ touchActive: true, startPageX: 100, startPageY: 300, startTimeStamp: 1000, currentPageX: 100, currentPageY: pageY, currentTimeStamp: time, previousPageX: 100, previousPageY: y, previousTimeStamp: time - 30 }] } }; };
  await fireEvent(stepOf(task, name), 'responderGrant', touch(y));
  for (const part of [0.5, 1]) { const to = 300 + by * 62 * part, event = touch(to); await fireEvent(stepOf(task, name), 'responderMove', event); y = to; }
  if (!leave) { await fireEvent(stepOf(task, name), 'responderRelease', touch(y)); await pass(300); }
}

test('an order lab is put in order by dragging, and the whole order is checked at once', async () => {
  await toLabs('From idea to working model');
  await press(screen.getByLabelText(/^Lab 2: From idea to working model\. Put in order, 8 steps\./));
  const task = lab('project', 1), n = task.steps.length, mixed = lying(task);
  expect(screen.getByText('Hold a step and drag it up or down to its place.')).toBeTruthy();
  expect(screen.queryAllByRole('radio').length).toBe(0); // nothing to pick from
  expect(mixed).not.toEqual(task.steps);
  // the others make room while a step is held, and nothing is kept until it is let go
  await drag(task, mixed[0], 2, { leave: true });
  expect(stored('drafts')).toBeNull();
  expect(lying(task).indexOf(mixed[1])).toBe(0);
  await fireEvent(stepOf(task, mixed[0]), 'responderTerminate', {});
  await pass(300);
  expect(lying(task)).toEqual(mixed);
  await drag(task, mixed[0], 2);
  expect(lying(task)).toEqual([mixed[1], mixed[2], mixed[0], ...mixed.slice(3)]);
  // never beyond the ends, and back again by "Undo"
  await drag(task, mixed[0], 40);
  expect(lying(task)[n - 1]).toBe(mixed[0]);
  await press(screen.getByLabelText('Undo'));
  expect(lying(task)[2]).toBe(mixed[0]);
  // without dragging, for a screen reader
  await fireEvent(stepOf(task, mixed[0]), 'accessibilityAction', { nativeEvent: { actionName: 'up' } });
  expect(lying(task)[1]).toBe(mixed[0]);
  await fireEvent(stepOf(task, mixed[0]), 'accessibilityAction', { nativeEvent: { actionName: 'down' } });
  expect(lying(task)[2]).toBe(mixed[0]);
  // left and opened again, it lies as it was
  const now = lying(task);
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  await press(screen.getByLabelText(/^Lab 2: From idea to working model\./));
  expect(lying(task)).toEqual(now);
  // everything in order but the first step, which lies last
  const wish = [...task.steps.slice(1), task.steps[0]];
  for (let k = 0; k < n; k++) { const at = lying(task).indexOf(wish[k]); if (at !== k) await drag(task, wish[k], k - at); }
  expect(lying(task)).toEqual(wish);
  expect(screen.queryByText(/right|✓|✕/)).toBeNull(); // nothing is told before
  await press(screen.getByText('Check my order'));
  expect(screen.getByLabelText('Accuracy: 87 percent. 7 of 8 right')).toBeTruthy();
  expect(screen.getByText('7 of the 8 steps follow each other in the right order.')).toBeTruthy();
  expect(screen.getByText(new RegExp(`Step 1: ${task.steps[0]}\\. You had it too late, at 8\\.$`))).toBeTruthy();
  expect(screen.getByText(task.why)).toBeTruthy();
  // run again: the order is still there, to be made better
  await press(screen.getByText('Run this lab again'));
  expect(lying(task)).toEqual(wish);
  await drag(task, task.steps[0], -7);
  await press(screen.getByText('Check my order'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 8 of 8 right')).toBeTruthy();
  await press(screen.getByText('Next lab ›'));
  // a run that is left in the middle counts for nothing
  expect(screen.getByText('Lab 3 of 4: Sound step or mistake?')).toBeTruthy();
  await answerCard(lab('project', 2), true);
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  expect(stored('labs').best['project:2']).toBeUndefined();
  expect(screen.getByText(/1 of 4 passed\.$/)).toBeTruthy();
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
  const second = await cardOf(/^AI around you\./);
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
  expect((await cardOf(/^AI around you\./)).props.accessibilityState.disabled).toBe(true);
  await openLesson('The basics');
  await tab('Lab');
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, k < 6); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('2 of 3 stars')).toBeTruthy();
  await back();
  expect((await cardOf(/^The basics\./)).props.accessibilityLabel).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\. Labs passed: 1 of 3\.$/);
  expect((await cardOf(/^AI around you\./)).props.accessibilityState.disabled).toBe(false);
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
  await press(screen.getByText('Next lesson: AI around you ›'));
  await pass(600);
  expect(screen.getByText('AI around you')).toBeTruthy();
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

test('pairs are joined by hand: a wrong pair is told, and the missed ones can be joined again', async () => {
  await toLabs('AI around you');
  await press(screen.getByLabelText(/^Lab 1: Which AI is behind it\?\. Join the pairs, 6 pairs\./));
  const task = lab('around', 0);
  expect(screen.getByText(/Tap one on the left, then its partner on the right\. A pair counts when it is right at once\. What you miss can be tried again\. 0 of 6 joined\./)).toBeTruthy();
  // nothing is joined before something on the left is picked
  expect(screen.getByLabelText(task.pairs[0].right).props.accessibilityState.disabled).toBe(true);
  // a wrong partner first
  await press(screen.getByLabelText(task.pairs[0].left));
  await press(screen.getByLabelText(task.pairs[1].right));
  expect(screen.getByText(/^✕ That is not what a map app does\. Try another\. 0 of 6 joined\./)).toBeTruthy();
  await press(screen.getByLabelText(task.pairs[0].right));
  expect(screen.getByLabelText(`${task.pairs[0].left}, joined`)).toBeTruthy();
  expect(screen.getByText(new RegExp(`^✓ ${task.pairs[0].why.replace(/[.]/g, '\\.')} 1 of 6 joined\\.`))).toBeTruthy();
  for (let k = 1; k < task.pairs.length; k++) { await press(screen.getByLabelText(task.pairs[k].left)); await press(screen.getByLabelText(task.pairs[k].right)); }
  expect(screen.getByLabelText('Accuracy: 83 percent. 5 of 6 right')).toBeTruthy();
  expect(screen.getByText(new RegExp(`${task.pairs[0].left}: `))).toBeTruthy(); // the one that was missed is said again, with its reason
  expect(stored('labs').best['around:0']).toEqual({ right: 5, of: 6 });
  expect(screen.getByText('+20 points')).toBeTruthy();
  // only that one again: the others stay joined, and the lost points come too
  expect(screen.queryByTestId('retake')).toBeNull();
  await press(screen.getByText('Try the missed one again'));
  expect(screen.getByLabelText(`${task.pairs[1].left}, joined`)).toBeTruthy();
  expect(screen.getByText('You missed one pair. Here it is again.')).toBeTruthy();
  heard();
  await press(screen.getByLabelText('Read aloud'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toMatch(/^You missed one pair\. Here it is again\. /);
  // it is still said after leaving the lab
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  await press(screen.getByLabelText(/^Lab 1: Which AI is behind it\?/));
  expect(screen.getByTestId('retake')).toBeTruthy();
  expect(screen.getByLabelText(task.pairs[0].left).props.accessibilityState.disabled).toBe(false);
  await press(screen.getByLabelText(task.pairs[0].left)); await press(screen.getByLabelText(task.pairs[0].right));
  expect(screen.getByLabelText('Accuracy: 100 percent. 6 of 6 right')).toBeTruthy();
  expect(screen.getByText('+4 points')).toBeTruthy();
  expect(stored('labs').best['around:0']).toEqual({ right: 6, of: 6 });
  expect(stored('journey').firsts).toEqual({ 'lab around:0': 0 });
  // the whole lab again is no retake of what was missed
  await press(screen.getByText('Run this lab again'));
  expect(screen.queryByTestId('retake')).toBeNull();
});

test('a prompt is built from parts, and what comes back depends on the parts that were chosen', async () => {
  await toLabs('Talking to a chatbot');
  await press(screen.getByLabelText(/^Lab 1: Build a prompt\. Build it from parts, 8 parts\./));
  const task = lab('prompts', 0), good = task.parts.filter((p) => p.good), bad = task.parts.filter((p) => !p.good);
  expect(screen.getByText('Choose 4 more')).toBeTruthy();
  // three that belong and one that does not
  for (const part of [...good.slice(0, 3), bad[0]]) await press(screen.getByRole('checkbox', { name: part.text }));
  expect(screen.getByText('4 of 4 parts')).toBeTruthy();
  // a fifth cannot be added, and one can be taken out again
  await press(screen.getByRole('checkbox', { name: good[3].text }));
  expect(screen.getByRole('checkbox', { name: good[3].text }).props.accessibilityState.checked).toBe(false);
  await press(screen.getByText('Send it'));
  expect(screen.getByLabelText('Accuracy: 75 percent. 3 of 4 right')).toBeTruthy();
  expect(screen.getByText(`What came back: "${task.replies[1]}"`)).toBeTruthy();
  expect(screen.getByText(new RegExp(`Not this one: "${bad[0].text}"\\.`))).toBeTruthy();
  expect(screen.getByText(new RegExp(`Left out: "${good[3].text.replace(/[.]/g, '\\.')}"\\.`))).toBeTruthy();
  // again, with the four that belong: the best answer comes back
  await press(screen.getByText('Run this lab again'));
  await press(screen.getByLabelText('Start over'));
  for (const part of good) await press(screen.getByRole('checkbox', { name: part.text }));
  await press(screen.getByText('Send it'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 4 of 4 right')).toBeTruthy();
  expect(screen.getByText(`What came back: "${task.replies[2]}"`)).toBeTruthy();
});

test('sentences are labelled by hand, and a model that really learns from the labels is tried on new ones', async () => {
  await toLabs('Data and datasets');
  await press(screen.getByLabelText(/^Lab 1: Label the data, then teach\. Label and teach, 8 sentences\./));
  const task = lab('data', 0);
  expect(screen.getByText('0 of 8 labelled. What has no label teaches nothing.')).toBeTruthy();
  // every label the wrong way round: the model learns exactly that
  for (const item of task.items) await press(screen.getByLabelText(`${task.groups[1 - item.label]}: ${item.text}`));
  await press(screen.getByText('Teach the model with these labels'));
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 6 right')).toBeTruthy();
  expect(screen.getByText('You labelled 0 of 8 as they are. The model you taught got 0 of 6 new ones right.')).toBeTruthy();
  // labelled as they are, it gets the new ones right
  await press(screen.getByText('Run this lab again'));
  for (const item of task.items) await press(screen.getByLabelText(`${task.groups[item.label]}: ${item.text}`));
  expect(screen.getByText('8 of 8 labelled. What has no label teaches nothing.')).toBeTruthy();
  await press(screen.getByText('Teach the model with these labels'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 6 of 6 right')).toBeTruthy();
  expect(screen.getByText(task.why)).toBeTruthy();
});

test('a mix of examples is chosen for two groups, and the model is as fair as it is to the group it serves worst', async () => {
  await toLabs('Fair, safe and honest AI');
  await press(screen.getByLabelText(/^Lab 1: A fair mix\. Choose the mix, 10 examples\./));
  // as it begins, all ten are of one accent: perfect for that one, useless for the other
  expect(screen.getByText('10 from Accent A, 0 from Accent B')).toBeTruthy();
  expect(screen.getByText('10 of 10 right')).toBeTruthy();
  expect(screen.getByText('0 of 10 right')).toBeTruthy();
  await press(screen.getByText('Train it with this mix'));
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 10 right')).toBeTruthy();
  expect(screen.getByText(/the model got 10 of 10 right for the one and 0 of 10 for the other/)).toBeTruthy();
  // with some of each, it works for both
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < 5; k++) await fireEvent(screen.getByLabelText('Recordings from Accent B'), 'accessibilityAction', { nativeEvent: { actionName: 'increment' } });
  expect(screen.getByText('5 from Accent A, 5 from Accent B')).toBeTruthy();
  expect(screen.getAllByText('10 of 10 right').length).toBe(2);
  await press(screen.getByText('Train it with this mix'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
});

test('the work on a table is still there after leaving the lab, after its result, and after the app was closed', async () => {
  await toLabs('Cleaning data');
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\./));
  await clean(lab('cleaning', 0), [7]); // one fault is overlooked
  // left in the middle, and opened again
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\..*Begun: go on where you were$/));
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy();
  await press(screen.getByText('The table is clean: train on it'));
  expect(screen.getByLabelText('Accuracy: 83 percent. 5 of 6 right')).toBeTruthy();
  // from the result back to the work: only what was missed is left to do
  await press(screen.getByText('Run this lab again'));
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy();
  // after the app was closed it is there too
  await start({ again: true });
  await openLesson('Cleaning data');
  await tab('Lab');
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\./));
  expect(screen.getByLabelText('Row 5, Age: 12, corrected')).toBeTruthy();
  await press(screen.getByLabelText('Row 8, Name: Priya'));
  await press(screen.getByText('Remove the row'));
  await press(screen.getByText('The table is clean: train on it'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 6 of 6 right')).toBeTruthy();
  // running it again still has the work, and "Start over" begins afresh
  await press(screen.getByText('Run this lab again'));
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy();
  await press(screen.getByLabelText('Start over'));
  expect(screen.getByLabelText('Row 2, Height (cm): 1.50 (m)')).toBeTruthy();
});

test('changes can be undone and redone, and starting over can be taken back as well', async () => {
  await toLabs('Cleaning data');
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\./));
  const off = (name) => screen.getByLabelText(name).props.accessibilityState.disabled;
  expect([off('Undo'), off('Redo'), off('Start over')]).toEqual([true, true, true]);
  await press(screen.getByLabelText('Row 2, Height (cm): 1.50 (m)'));
  await write('150');
  await press(screen.getByLabelText('Row 1, Name: Asha'));
  await press(screen.getByText('Remove the row')); // a mistake
  await press(screen.getByLabelText('Undo'));
  expect(screen.getByLabelText('Row 1, Name: Asha')).toBeTruthy();
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy();
  await press(screen.getByLabelText('Redo'));
  expect(screen.getByLabelText('Row 1, Name: Asha, row removed')).toBeTruthy();
  await press(screen.getByLabelText('Start over'));
  expect(screen.getByLabelText('Row 2, Height (cm): 1.50 (m)')).toBeTruthy();
  await press(screen.getByLabelText('Undo'));
  expect(screen.getByLabelText('Row 2, Height (cm): 150, corrected')).toBeTruthy();
  // a value can be put back on its own too
  await press(screen.getByLabelText('Row 2, Height (cm): 150, corrected'));
  await press(screen.getByText('Put the old value back'));
  expect(screen.getByLabelText('Row 2, Height (cm): 1.50 (m)')).toBeTruthy();
});

test('cards that were answered are still answered when a lab is opened again', async () => {
  await toLabs('Rules or learning?');
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  const task = lab('rules', 1), { peek } = require('../store'), labs = peek('labs');
  for (let k = 0; k < 3; k++) { await answerCard(task, true); await press(screen.getByText('Next ›')); }
  expect(stored('drafts').work['rules:1'].cards.answers.length).toBe(3);
  expect(peek('labs')).toBe(labs); // the home screen listens to it
  const shown = task.cards.find((c) => screen.queryByText(c.text)).text;
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  expect(screen.getByText('Card 4 of 10')).toBeTruthy();
  expect(screen.getByText(shown)).toBeTruthy();
  for (let k = 3; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  // the run is over: next time it begins with the first card
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  expect(screen.getByText('Card 1 of 10')).toBeTruthy();
});

test('a tap in a lab leaves alone what the home screen and the quiz listen to, so that they are not drawn again each time', async () => {
  const { peek } = require('../store');
  await toLabs('Cleaning data');
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\./));
  const names = ['labs', 'journey', 'settings', 'progress', 'challenges', 'reads'], before = names.map(peek);
  await press(screen.getByLabelText('Row 1, Name: Asha'));
  await press(screen.getByText('Remove the row'));
  await press(screen.getByLabelText('Undo'));
  expect(stored('drafts').work['cleaning:0']).toBeTruthy();
  names.forEach((name, k) => expect(peek(name)).toBe(before[k]));
});

test('a card lab says what its words mean before the answer, and reads that aloud with the first card only', async () => {
  await toLabs('The basics', { settings: { sound: true, readQuiz: true, stars: 0 } });
  const task = lab('basics', 2);
  heard();
  await press(screen.getByLabelText(/^Lab 3: Three ways to learn/)); await pass(600);
  for (const fact of task.facts) expect(screen.getByText(fact)).toBeTruthy();
  expect(heard().join(' ')).toContain(task.facts[0]);
  await answerCard(task, true); await pass(600); heard();
  expect(screen.queryByText(task.facts[0])).toBeNull(); // the verdict has the room
  await press(screen.getByText('Next ›')); await pass(600);
  expect(screen.getByText(task.facts[0])).toBeTruthy();
  const next = heard().join(' ');
  expect(next).toContain(task.ask);
  expect(next).not.toContain(task.facts[0]);
});

test('an order that was begun before steps were dragged begins afresh, and is read aloud with its steps', async () => {
  await toLabs('AI around you', { settings: { sound: true, readQuiz: true, stars: 0 }, extra: { 'ai-tutor:drafts': { work: { 'around:2': { cards: { attempt: 1, at: 2, answers: [0, 1] } } } } } });
  const task = lab('around', 2);
  heard();
  await press(screen.getByLabelText(/^Lab 3: How a suggestion is made/)); await pass(600);
  const said = heard().join(' ');
  expect(said).toContain(task.ask);
  lying(task).forEach((name, k) => expect(said).toContain(`${k + 1}: ${name}.`));
});

test('only the missed cards are tried again, as often as needed, also after leaving the lab', async () => {
  await toLabs('Rules or learning?');
  const task = lab('rules', 1), n = task.cards.length, sum = () => Object.values((stored('journey') || { points: {} }).points).reduce((a, b) => a + b, 0), before = sum();
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  const missed = [];
  for (let k = 0; k < n; k++) { const card = await answerCard(task, k > 1); if (k < 2) missed.push(card.text); await press(screen.getByText(k < n - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 80 percent. 8 of 10 right')).toBeTruthy();
  expect(screen.getByText('Try what you missed again now: you can still get full marks.')).toBeTruthy();
  expect(screen.getByText('Next lab ›')).toBeTruthy(); // nobody has to
  expect(screen.queryByTestId('retake')).toBeNull();
  await press(screen.getByText('Try the 2 missed ones again'));
  expect(screen.getByText('Another try: card 1 of 2')).toBeTruthy();
  expect(screen.getByText('You missed this card before. Here it is again.')).toBeTruthy();
  heard();
  await press(screen.getByLabelText('Read aloud'));
  expect(heard().filter((t) => t !== '(stopped)')[0]).toMatch(/^You missed this card before\. Here it is again\. /);
  expect(missed).toContain((await answerCard(task, true)).text);
  await press(screen.getByText('Next ›'));
  // left in the middle, and gone on with
  await press(screen.getByLabelText('Back to the labs of this lesson'));
  await press(screen.getByLabelText(/^Lab 2: Which fits the job\?/));
  expect(screen.getByText('Another try: card 2 of 2')).toBeTruthy();
  expect(screen.getByTestId('retake')).toBeTruthy();
  await answerCard(task, false);
  await press(screen.getByText('See my accuracy'));
  expect(screen.getByLabelText('Accuracy: 90 percent. 9 of 10 right')).toBeTruthy();
  await press(screen.getByText('Try the missed one again'));
  await answerCard(task, true);
  await press(screen.getByText('See my accuracy'));
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  expect(screen.queryByText(/Try the missed/)).toBeNull();
  expect(sum() - before).toBe(40); // four points for each of the ten cards, as in one good run
  expect(stored('labs').best['rules:1']).toEqual({ right: 10, of: 10 });
  expect(screen.queryByText('All right at the very first try!')).toBeNull();
  // the whole lab again has all its cards
  await press(screen.getByText('Run this lab again'));
  expect(screen.getByText('Card 1 of 10')).toBeTruthy();
  expect(screen.queryByTestId('retake')).toBeNull();
});

test('labs that are all right in their very first run are counted, and how many in a row', async () => {
  await toLabs('From idea to working model', { extra: { 'ai-tutor:journey': { days: {}, heard: {}, last: null, marks: [], earned: {}, points: {}, paid: {}, ever: {}, places: {}, missed: [], certified: {}, firsts: { 'quiz basics': 1, 'quiz data': 1 }, row: { now: 2, best: 2 } } } });
  const task = lab('project', 2);
  await press(screen.getByLabelText(/^Lab 3: Sound step or mistake\?/));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByText('All right at the very first try!')).toBeTruthy();
  expect(screen.getByText('That is 3 so far, and 3 in a row.')).toBeTruthy();
  await pass(500);
  expect(stored('journey').row).toEqual({ now: 3, best: 3 });
  expect(Object.keys(stored('journey').earned)).toEqual(expect.arrayContaining(['once1', 'row3']));
});

test('a threshold is set with the slider: both error rates move, and the result tells how it does on new cases', async () => {
  await toLabs('Error rates and thresholds');
  await press(screen.getByLabelText(/^Lab 1: A filter for spam\. Set the threshold, 40 scores/));
  expect(textOf(screen.getByTestId('gate-fpr').props.children)).toMatch(/^✕ False positive rate: \d+% \(at most 5%\)$/);
  const slider = screen.getByLabelText('Threshold');
  for (let k = 0; k < 10; k++) await fireEvent(screen.getByLabelText('Threshold'), 'accessibilityAction', { nativeEvent: { actionName: 'increment' } });
  expect(slider).toBeTruthy();
  expect(screen.getByText('Threshold: 0.60')).toBeTruthy();
  expect(textOf(screen.getByTestId('gate-fpr').props.children)).toBe('✓ False positive rate: 5% (at most 5%)');
  expect(textOf(screen.getByTestId('gate-fnr').props.children)).toBe('False negative rate: 20% (4 missed)');
  await press(screen.getByText('Use this threshold'));
  expect(screen.getByText('100%')).toBeTruthy();
  expect(screen.getByText(/With the threshold at 0\.60, .* On new cases they were 5% and 15%\./)).toBeTruthy();
});

test('a graph is read with a touch or the slider: its values are shown, lines are hidden, and each place is checked', async () => {
  await toLabs('Reading the graphs');
  await press(screen.getByLabelText(/^Lab 1: A loss curve\. Read a graph, 4 places/));
  expect(screen.getByText('1 of 4: Where does it learn fastest?')).toBeTruthy();
  const place = async (step) => { const slider = () => screen.getByLabelText('Place on the graph'); for (let k = 0; k < 20 && Number(slider().props['aria-valuenow'] ?? slider().props.accessibilityValue.now) < step; k++) await fireEvent(slider(), 'accessibilityAction', { nativeEvent: { actionName: 'increment' } }); };
  await place(1);
  expect(screen.getByText('training: 0.74')).toBeTruthy();
  expect(screen.getByText('epoch 2')).toBeTruthy();
  await press(screen.getByLabelText('Show the line training'));
  expect(screen.getByLabelText('Show the line training').props.accessibilityState.checked).toBe(false);
  await press(screen.getByText('Here it is'));
  expect(screen.getByText('✓ Right.')).toBeTruthy();
  await press(screen.getByText('Next question ›'));
  await place(3); // epoch 4, but the lowest is at 14
  await press(screen.getByText('Here it is'));
  expect(screen.getByText('✕ Not there. It is at epoch 14.')).toBeTruthy();
  for (const step of [17, 16]) { await press(screen.getByText('Next question ›')); await place(step); await press(screen.getByText('Here it is')); }
  await press(screen.getByText('See my result'));
  expect(screen.getByText('75%')).toBeTruthy();
  expect(screen.getByText(/There the validation loss has its lowest value/)).toBeTruthy();
  // once more begins at the first question, with nothing placed
  await press(screen.getByText('Run this lab again'));
  expect(screen.getByText('1 of 4: Where does it learn fastest?')).toBeTruthy();
  expect(screen.getByText('Touch the graph, or move the slider.')).toBeTruthy();
});
