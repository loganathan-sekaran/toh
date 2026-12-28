// Where a control stands: the tour asks for it by the name the control gave.
import { useEffect } from 'react';
import { View } from 'react-native';
import { render } from '@testing-library/react-native';
import { known, measure, useSpot } from '../spots';
const assert = require('node:assert/strict');

function Probe({ name, answer }) {
  const ref = useSpot(name);
  // what a phone answers when it is asked where this stands
  useEffect(() => { if (ref.current && answer !== undefined) ref.current.measureInWindow = (tell) => { if (answer) tell(...answer); }; });
  return <View ref={ref} />;
}

test('a control is found by its name while it is on the screen, and no longer after', async () => {
  expect(known('probe')).toBe(false);
  expect(await measure('probe')).toBeNull();
  const shown = await render(<Probe name="probe" answer={[10, 20, 120, 44]} />);
  expect(known('probe')).toBe(true);
  expect(await measure('probe')).toEqual({ x: 10, y: 20, width: 120, height: 44 });
  await shown.unmount();
  expect(known('probe')).toBe(false);
  expect(await measure('probe')).toBeNull();
});

test('of several things with one name, the one that can be seen is taken', async () => {
  await render(<><Probe name="twice" answer={[0, 0, 0, 0]} /><Probe name="twice" answer={[5, 6, 70, 80]} /></>);
  expect(await measure('twice')).toEqual({ x: 5, y: 6, width: 70, height: 80 });
});

test('something that cannot say where it is, or never answers, is not on the screen', async () => {
  await render(<Probe name="hidden" answer={[0, 0, 0, 0]} />);
  expect(await measure('hidden')).toBeNull();
  await render(<Probe name="silent" answer={null} />);
  expect(await measure('silent')).toBeNull(); // it gives up after a moment
});

test('a page is moved just far enough to bring a control into view, and only what is seen is pointed at', () => {
  const { moveFor, nudge, seenIn } = require('../spots');
  const view = { x: 0, y: 200, width: 360, height: 300 };
  // inside already
  assert.equal(moveFor({ x: 10, y: 250, width: 300, height: 80 }, view), 0);
  // below the fold: down by what is hidden, and a little room
  assert.equal(moveFor({ x: 10, y: 460, width: 300, height: 80 }, view), 50);
  // above: back up
  assert.equal(moveFor({ x: 10, y: 150, width: 300, height: 80 }, view), -60);
  // taller than the view: only as far as its top allows
  assert.equal(moveFor({ x: 10, y: 260, width: 300, height: 400 }, view), 50);
  assert.equal(moveFor(null, view), 0);
  assert.equal(moveFor({ x: 0, y: 0, width: 10, height: 10 }, null), 0);
  // what can be seen of it
  assert.deepEqual(seenIn({ x: 10, y: 460, width: 300, height: 80 }, view), { x: 10, y: 460, width: 300, height: 40 });
  assert.equal(seenIn({ x: 10, y: 490, width: 300, height: 80 }, view), null); // too little to point at
  assert.equal(seenIn({ x: 10, y: 600, width: 300, height: 80 }, view), null);
  assert.deepEqual(seenIn({ x: 1, y: 2, width: 3, height: 4 }, null), { x: 1, y: 2, width: 3, height: 4 });
  assert.equal(seenIn(null, view), null);
  // nobody is known as this: nothing happens
  nudge('nobody', 20);
});

test('what scrolls can be asked to move, and to go back to its top', async () => {
  const { nudge, useMover } = require('../spots');
  const moves = [], control = { current: { by: (dy) => moves.push(dy), top: () => moves.push('top') } };
  function Holder() { useMover('page', control); return null; }
  const shown = await render(<Holder />);
  nudge('page', 40); nudge('page', null);
  assert.deepEqual(moves, [40, 'top']);
  await shown.unmount();
  nudge('page', 10);
  assert.deepEqual(moves, [40, 'top']);
});
