// Every lesson opens, and every one of its tabs draws, for learners of several kinds.
import { screen } from '@testing-library/react-native';
import { LEARNER, back, pass, press, start } from './app';
import { wayFor } from '../path';

afterEach(() => { jest.useRealTimers(); });

const textOf = (node) => (typeof node === 'string' || typeof node === 'number' ? String(node) : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
const escaped = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

async function walk(grade, { train = [] } = {}) {
  await start({ learner: { ...LEARNER, grade, level: grade === 'depth' ? 'depth' : LEARNER.level }, settings: { sound: false } });
  const way = wayFor({ grade, part: 0 }), seen = [];
  for (const lesson of [...way.lessons, ...way.later]) {
    const card = screen.queryByLabelText(new RegExp(`^${escaped(lesson.name)}\\.`));
    if (!card) { const more = screen.queryByText(/^Show \d+ lessons for higher classes/); if (more) await press(more); }
    await press(screen.getByLabelText(new RegExp(`^${escaped(lesson.name)}\\.`)));
    await pass(500);
    const tabs = screen.getAllByRole('tab').map(textOf);
    for (const name of tabs) {
      await press(screen.getAllByRole('tab').find((t) => textOf(t) === name));
      await pass(300);
      if (train.includes(name)) for (const title of ['One step', 'Step', 'Train', 'Play', 'Go!', 'Let it play itself']) { const button = screen.queryByText(title); if (button) { await press(button); await pass(1500); } }
    }
    seen.push(`${lesson.key}: ${tabs.join(' ')}`);
    await back();
  }
  return seen;
}

test('someone with some experience: every lesson and every tab', async () => {
  const seen = await walk('none', { train: ['Watch'] });
  expect(seen.length).toBe(26);
  expect(seen).toContain('basics: Ideas Quiz');
  expect(seen.find((s) => s.startsWith('digits'))).toBe('digits: Ideas Watch Inside Scores Test Quiz Design');
  expect(seen.find((s) => s.startsWith('hanoi'))).toBe('hanoi: Ideas Watch Inside Scores Tries Quiz Design');
}, 240000);

test('a child in class 1: three tabs, and the words of that class', async () => {
  const seen = await walk('1', { train: ['Watch'] });
  expect(seen.filter((s) => !/: Story( Watch)?( Play)? Quiz$/.test(s))).toEqual([]);
  expect(seen.length).toBeGreaterThanOrEqual(20);
}, 240000);

test('class 9: the lesson of the class comes first, and all 27 open', async () => {
  const seen = await walk('9');
  expect(seen.length).toBe(27);
  expect(seen[0]).toBe('school: Ideas Quiz');
}, 240000);
