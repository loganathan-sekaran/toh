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
// Something that scrolls says so under a name, and the tour can ask it to move what it holds: `by` so
// many points down the page, or back to its `top`.
const movers = new Map();
export function useMover(name, control) {
  useEffect(() => { movers.set(name, control); return () => { if (movers.get(name) === control) movers.delete(name); }; }, [name]);
}
export const nudge = (name, by) => { const control = movers.get(name); if (control && control.current) { if (by === null) control.current.top(); else control.current.by(by); } };
// What of `rect` can be seen inside `view`: the part they share, or null when that is too little to point at.
export function seenIn(rect, view) {
  if (!rect || !view) return rect || null;
  const x = Math.max(rect.x, view.x), y = Math.max(rect.y, view.y), right = Math.min(rect.x + rect.width, view.x + view.width), foot = Math.min(rect.y + rect.height, view.y + view.height);
  return right - x >= 24 && foot - y >= 24 ? { x, y, width: right - x, height: foot - y } : null;
}
// How far the page has to move so that `rect` stands inside `view` with a little room: more than 0 is
// further down the page, less is back up, and 0 when it is in view already or would not fit anyway.
export function moveFor(rect, view, room = 10) {
  if (!rect || !view) return 0;
  const below = rect.y + rect.height + room - (view.y + view.height), above = view.y + room - rect.y;
  return below > 0 ? Math.round(Math.min(below, Math.max(0, rect.y - view.y - room))) : above > 0 ? -Math.round(above) : 0;
}
export const known = (name) => (spots.get(name) || new Set()).size > 0;
