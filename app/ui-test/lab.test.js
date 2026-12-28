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

test('the cleanup lab goes through a table row by row, and a run with every row right is 100 percent accurate', async () => {
  await toLabs('Cleaning data');
  expect(screen.getByText('Clean a dataset')).toBeTruthy();
  expect(screen.getByText(/0 of 4 passed\.$/)).toBeTruthy();
  expect(screen.getAllByText('Not tried yet').length).toBe(3);
  // the advanced lab waits for the regular ones
  expect(screen.getByLabelText(/^Advanced lab: Weather records\..*Locked\. Opens when the regular labs of this lesson are passed$/).props.accessibilityState.disabled).toBe(true);
  await press(screen.getByLabelText(/^Lab 1: Pupils of a class\. Clean the table, 9 rows\. Not tried yet$/));
  const table = lab('cleaning', 0), before = stored('journey');
  expect(screen.getByText('Lab 1 of 4: Pupils of a class')).toBeTruthy();
  for (let k = 0; k < table.cards.length; k++) {
    expect(screen.getByText(`Row ${k + 1} of ${table.cards.length}`)).toBeTruthy();
    expect(screen.getByLabelText(new RegExp(`^Row ${k + 1}: Name ${table.cards[k].cells[0]}`))).toBeTruthy();
    // nothing goes on before a decision
    expect(screen.getByText(k < table.cards.length - 1 ? 'Next ›' : 'See my accuracy')).toBeTruthy();
    await press(screen.getByRole('radio', { name: new RegExp(`^[A-H]: ${table.bins[table.cards[k].bin]}$`) }));
    expect(screen.getByText('✓ Right.')).toBeTruthy();
    expect(screen.getByText(table.cards[k].why)).toBeTruthy();
    await press(screen.getByText(k < table.cards.length - 1 ? 'Next ›' : 'See my accuracy'));
  }
  expect(screen.getByLabelText('Accuracy: 100 percent. 9 of 9 right')).toBeTruthy();
  expect(screen.getByText('Every decision was right. Well trained.')).toBeTruthy();
  expect(screen.getByLabelText('3 of 3 stars')).toBeTruthy(); // drawn, as after a quiz
  expect(screen.getByText('+36 points')).toBeTruthy();
  expect(stored('labs').best['cleaning:0']).toEqual({ right: 9, of: 9 });
  await pass(500);
  const points = (j) => Object.values(j.points).reduce((a, b) => a + b, 0);
  expect(points(stored('journey')) - points(before)).toBe(36);
  // the first lab passed brings the first lab badge
  expect(stored('journey').earned.lab1).toBeTruthy();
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

test('a wrong decision is told with the right bin and its reason, only the first answer counts, and the better run stays', async () => {
  await toLabs('Rules or learning?');
  await press(screen.getByLabelText(/^Lab 1: Which fits the job\?/));
  const task = lab('rules', 0);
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
  expect(stored('labs').best['rules:0']).toEqual({ right: 6, of: 10 });
  // once more, all right: it pays nothing more today, and the better run stays
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, true); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 100 percent. 10 of 10 right')).toBeTruthy();
  expect(screen.queryByText(/^\+\d+ points$/)).toBeNull();
  expect(stored('labs').best['rules:0']).toEqual({ right: 10, of: 10 });
  // a worse run after it does not take that away
  await press(screen.getByText('Run this lab again'));
  for (let k = 0; k < task.cards.length; k++) { await answerCard(task, false); await press(screen.getByText(k < task.cards.length - 1 ? 'Next ›' : 'See my accuracy')); }
  expect(screen.getByLabelText('Accuracy: 0 percent. 0 of 10 right')).toBeTruthy();
  expect(screen.getByText(/Your best run of this lab: 100%\. It is passed\./)).toBeTruthy();
  expect(stored('labs').best['rules:0']).toEqual({ right: 10, of: 10 });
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
  await press(screen.getByLabelText(/^Advanced lab: Weather records\. Clean the table, 10 rows, double points\. Not tried yet$/));
  const table = lab('cleaning', 3);
  expect(table.hard).toBe(true);
  expect(screen.getByText('Advanced lab: Weather records')).toBeTruthy();
  for (let k = 0; k < table.cards.length; k++) {
    await press(screen.getByRole('radio', { name: new RegExp(`^[A-H]: ${table.bins[k === 0 ? (table.cards[k].bin + 1) % 3 : table.cards[k].bin]}$`) })); // the first row wrongly
    await press(screen.getByText(k < table.cards.length - 1 ? 'Next ›' : 'See my accuracy'));
  }
  expect(screen.getByLabelText('Accuracy: 90 percent. 9 of 10 right')).toBeTruthy();
  expect(screen.getByText('+72 points')).toBeTruthy(); // 9 right, 4 points each, doubled
  expect(screen.getByLabelText('2 of 3 stars')).toBeTruthy();
  await pass(500);
  expect(Object.keys(stored('journey').earned)).toEqual(expect.arrayContaining(['lab1', 'labLeap']));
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
  await press(screen.getByLabelText(/^Lab 1: Learned or programmed\?/));
  const task = lab('basics', 0);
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
  expect((await cardOf(/^The basics\./)).props.accessibilityLabel).toMatch(/Done, 3 of 3 stars, quiz 6 of 6\. Labs passed: 1 of 2\.$/);
  expect((await cardOf(/^Data and datasets\./)).props.accessibilityState.disabled).toBe(false);
});


test('a lab is read aloud like a quiz: the task and its lettered choices, then the verdict and its reason', async () => {
  const { heard } = require('./app');
  await start({ settings: { sound: true, effects: 'off', stars: 0 } });
  await openLesson('Rules or learning?');
  await tab('Lab');
  heard();
  await press(screen.getByLabelText(/^Lab 1: Which fits the job\?/));
  await pass(600);
  const task = lab('rules', 0), card = task.cards.find((c) => screen.queryByText(c.text));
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
