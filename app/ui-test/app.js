// Starts the whole app for a test, as a learner who has been here before, and brings it to the home screen.
import { act, fireEvent, render, screen } from '@testing-library/react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import App from '../App';

// `toured`: the tour at the start has been seen. tour.test.js looks at it.
const { LESSONS, trains } = require('../path'), LESSON_KEYS = LESSONS.map((lesson) => lesson.key);
export const LEARNER = { name: 'Asha', asked: true, voiced: true, turned: true, level: 'some', grade: 'none', rating: 5, part: 0, stage: 'work', knows: [], toured: true };

// Lets time pass, with everything that is due in it.
// A celebration (a badge, a goal, a rank) is a screen of its own that waits for "Continue". The tests tap it
// away as soon as it shows, as a learner would, except where `global.celebrations` is 'keep': celebrate.test.js
// looks at them.
export const pass = async (ms) => {
  await act(async () => { jest.advanceTimersByTime(ms); });
  for (let k = 0; k < 12 && global.celebrations !== 'keep' && screen.queryByText('See my progress') && screen.queryByText('Continue'); k++) {
    await fireEvent.press(screen.getByText('Continue'));
    await act(async () => { jest.advanceTimersByTime(50); });
  }
  // The tour at the start is skipped in the same way, except where `global.tour` is 'keep': tour.test.js looks at it.
  if (global.tour !== 'keep' && screen.queryByLabelText('Skip the tour')) { await fireEvent.press(screen.getByLabelText('Skip the tour')); await act(async () => { jest.advanceTimersByTime(50); }); }
};
export const press = async (element) => { await fireEvent.press(element); await pass(50); };
// What the voice has been given since the last call, without the marks for a stop.
let read = 0;
export const heard = () => { const fresh = global.voice.said.slice(read); read = global.voice.said.length; return fresh; };
// Lets the voice finish `n` of the things it was given, one after the other.
export const speak = async (n = 1) => { for (let i = 0; i < n; i++) { await act(async () => { global.voice.finish(); }); await pass(20); } };

// Every lab of every lesson with three stars, for tests that are about something else:
// then the labs hold nothing up. lab.test.js looks at the labs themselves.
export const LABS_DONE = { 'ai-tutor:labs': { best: Object.fromEntries(['basics', 'around', 'rules', 'numbers', 'prompts', 'data', 'cleaning', 'networks', 'phases', 'outcomes', 'thresholds', 'graphs', 'faces', 'wordpics', 'sounds', 'madeup', 'finding', 'transfer', 'speech', 'translate', 'robots', 'howtrained', 'invented', 'project', 'tools', 'trust'].flatMap((key) => [0, 1, 2, 3].map((k) => [`${key}:${k}`, { right: 8, of: 8 }]))) } };
// The explanation in front of each training is behind them too, unless `meet` is set: meet.test.js looks at it.
// `again` starts the app once more with everything it has kept, as after closing it or installing an update.
export async function start({ learner = LEARNER, settings = {}, extra = {}, again = false, meet = false, untrained = false, begin = false } = {}) {
  jest.useFakeTimers();
  global.voice.reset(); read = 0;
  if (again) { await screen.unmount(); await pass(50); await render(<App />); await pass(100); const first = screen.queryByLabelText(/^Easy Learn AI\./); if (first) await press(first); await pass(1000); heard(); return screen; }
  for (const key of Object.keys(AsyncStorage.kept)) delete AsyncStorage.kept[key];
  // every lesson is open in the tests, unless one asks for stars: most of them open a lesson in the middle of the way
  // and every lesson counts as read to its end, so that its quiz is open: flow.test.js looks at the order of a lesson
  const keep = { 'ai-tutor:met': { times: 3 }, 'ai-tutor:settings': { sound: true, effects: 'off', stars: 0, testing: false, ...settings }, 'ai-tutor:reads': { done: Object.fromEntries(LESSON_KEYS.map((key) => [key, true])) }, ...extra };
  if (!meet) { const tries = keep['ai-tutor:tries'] || {}; keep['ai-tutor:tries'] = { ...tries, kept: { met: Object.fromEntries(LESSON_KEYS.map((key) => [key, true])), ...tries.kept } }; }
  // and so are the pages with the model before its training, unless `begin` is set: begin.test.js looks at them
  if (!begin) { const tries = keep['ai-tutor:tries'] || {}; keep['ai-tutor:tries'] = { ...tries, kept: { begun: Object.fromEntries(LESSON_KEYS.map((key) => [key, true])), ...tries.kept } }; }
  // every model counts as trained once, unless `untrained` is set: training.test.js looks at that
  if (!untrained) { const trip = keep['ai-tutor:journey'] || {}; keep['ai-tutor:journey'] = { ...trip, ever: { ...Object.fromEntries(LESSON_KEYS.filter(trains).map((key) => [key, 1])), ...trip.ever } }; }
  if (learner) keep['ai-tutor:learner'] = learner;
  for (const [key, value] of Object.entries(keep)) AsyncStorage.kept[key] = JSON.stringify(value);
  await render(<App />);
  await pass(100);
  // the opening: a tap skips it
  const opening = screen.queryByLabelText(/^Easy Learn AI\./);
  if (opening) await press(opening);
  await pass(1000);
  heard();
  return screen;
}

// The card of a lesson on the home screen: on the page for today, or else on the page of one of the levels.
export const cardOf = async (name) => {
  const card = () => screen.queryByLabelText(name instanceof RegExp ? name : new RegExp(`^${name}`));
  for (const tab of screen.getAllByRole('tab')) { if (card()) break; await press(tab); }
  return card();
};
// A lesson that was read before opens on a menu of its steps. The tests go on into the lesson itself, as
// they did before there was a menu, unless `menu` is 'keep': flow.test.js looks at the menu.
export const openLesson = async (name, menu) => {
  await press(await cardOf(name)); await pass(400);
  if (menu !== 'keep' && screen.queryByTestId('flow-lesson')) { await press(screen.getByTestId('flow-lesson')); await pass(400); }
};
export const tab = async (name) => { await press(screen.getByRole('tab', { name })); await pass(400); };
export const back = async () => { await press(screen.getByLabelText('Back to lessons')); await pass(600); };
// After a quiz comes its score, and "Continue" leads to the screen with what comes next. This goes there,
// if it is not there yet.
export const onward = async () => { const go = screen.queryByText('Continue ›'); if (go) await press(go); };
// One of the steps on that screen, by its title.
export const option = async (title) => { await onward(); return screen.getByText(title); };
export const stored = (name) => JSON.parse(AsyncStorage.kept[`ai-tutor:${name}`] || 'null');

export const textOf = (node) => (typeof node === 'string' || typeof node === 'number' ? String(node) : Array.isArray(node) ? node.map(textOf).join('') : node && node.props ? textOf(node.props.children) : '');
export const nameOf = (element) => element.props.accessibilityLabel || element.props['aria-label'] || textOf(element);
const ROLES = ['button', 'tab', 'radio', 'switch'];
// Presses everything on the screens that can be pressed, each thing once, wherever that leads.
// `skip` leaves some out, and `most` limits how many. Returns the names of what was pressed.
export async function tapAll({ skip = /^$/, most = 120 } = {}) {
  const done = new Set();
  for (let k = 0; k < most; k++) {
    const next = ROLES.flatMap((role) => screen.queryAllByRole(role)).find((e) => !done.has(nameOf(e)) && !skip.test(nameOf(e)) && !e.props.disabled && !(e.props.accessibilityState || {}).disabled);
    if (!next) break;
    done.add(nameOf(next));
    await press(next);
    await pass(300);
  }
  return [...done];
}
// Tells the scenes how much room they have, which a phone does by itself.
export async function layOut(width = 390, height = 420) {
  for (const picture of screen.queryAllByRole('image')) if (picture.props.onLayout) await fireEvent(picture, 'layout', { nativeEvent: { layout: { x: 0, y: 0, width, height } } });
  await pass(400);
}
