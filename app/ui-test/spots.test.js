// Where a control stands: the tour asks for it by the name the control gave.
import { useEffect } from 'react';
import { View } from 'react-native';
import { render } from '@testing-library/react-native';
import { known, measure, useSpot } from '../spots';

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
