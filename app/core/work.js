// The work in a lab: what was done so far, and the way back and forth through it. It is plain data and is
// kept (see useWork.js), so that it is still there when the lab is opened again.
//   { now, past, future, key }   `past` and `future` are earlier and undone states, the nearest one last
const MOST = 40; // so many steps back are kept
const begun = (first) => ({ now: first, past: [], future: [], key: null });
// Something was done. Several changes with the same `key`, such as moving one slider, are one step back.
function put(work, now, key = null) {
  if (JSON.stringify(now) === JSON.stringify(work.now)) return work;
  if (key !== null && key === work.key) return { ...work, now, future: [] };
  return { now, past: [...work.past, work.now].slice(-MOST), future: [], key };
}
const undo = (work) => (work.past.length ? { now: work.past[work.past.length - 1], past: work.past.slice(0, -1), future: [...work.future, work.now], key: null } : work);
const redo = (work) => (work.future.length ? { now: work.future[work.future.length - 1], past: [...work.past, work.now], future: work.future.slice(0, -1), key: null } : work);
// Whether what was kept can be gone on with: it has the parts that this kind of work has.
const usable = (work, first) => !!work && Array.isArray(work.past) && Array.isArray(work.future) && !!work.now && Object.keys(first).every((name) => work.now[name] !== undefined);

module.exports = { MOST, begun, put, redo, undo, usable };
