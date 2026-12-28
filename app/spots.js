// The places of the controls that the tour points at. A control says under which name it is known,
// and the tour asks where on the screen it stands. Several things can carry the same name (every
// lesson that is kept open has its own row of tabs): the one that can be seen is taken.
import { useEffect, useRef } from 'react';

const spots = new Map(); // name: the refs of what carries it

export function useSpot(name) {
  const ref = useRef(null);
  useEffect(() => {
    if (!spots.has(name)) spots.set(name, new Set());
    spots.get(name).add(ref);
    return () => { spots.get(name).delete(ref); };
  }, [name]);
  return ref;
}

const where = (node) => new Promise((done) => {
  if (!node || !node.measureInWindow) { done(null); return; }
  const wait = setTimeout(() => done(null), 250); // a device that never answers
  node.measureInWindow((x, y, width, height) => { clearTimeout(wait); done(width > 0 && height > 0 ? { x, y, width, height } : null); });
});
// Where the control of that name stands in the window: { x, y, width, height }, or null when it is
// not on the screen.
export async function measure(name) {
  for (const ref of spots.get(name) || []) { const rect = await where(ref.current); if (rect) return rect; }
  return null;
}
export const known = (name) => (spots.get(name) || new Set()).size > 0;
