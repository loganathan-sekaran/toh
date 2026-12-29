// The work in one lab, kept with the learner's things until it is begun afresh (see core/work.js). It is
// there again after leaving the lab, after its result, and after the app was closed. It changes with every
// tap, so it is a value of its own in the store: only the lab that is open is drawn again.
import { begun, put, redo, undo, usable } from './core/work';
import { peek, setStored, useStored } from './store';

const keep = (id, part) => { const work = { ...peek('drafts').work }; if (part) work[id] = part; else delete work[id]; setStored('drafts', { ...peek('drafts'), work }); };
// What was done in a lab so far, and undefined when it was not begun.
export const draftOf = (id) => peek('drafts').work[id];
// Forgets the work of a lab, so that it begins as at the first time.
export const forget = (id) => { if (draftOf(id)) keep(id); };

export function useWork(id, first) {
  const [drafts] = useStored('drafts'), or = (kept) => (usable(kept, first) ? kept : begun(first)), work = or(drafts.work[id]);
  const set = (step) => keep(id, step(or(draftOf(id))));
  return {
    now: work.now,
    put: (part, key) => set((w) => put(w, { ...w.now, ...part }, key)),
    undo: () => set(undo), redo: () => set(redo),
    // beginning again is a step like any other, so that it can be taken back
    restart: () => set((w) => put(w, first)),
    canUndo: work.past.length > 0, canRedo: work.future.length > 0, changed: JSON.stringify(work.now) !== JSON.stringify(first),
  };
}
// Begins the work of a lab from something that was right before, such as the pairs that were joined well.
export const beginWith = (id, now) => keep(id, begun(now));
// The cards of a lab as far as they were answered: read once, when the lab is opened.
export const cardsOf = (id) => { const kept = draftOf(id); return kept && kept.cards ? kept.cards : null; };
export const keepCards = (id, cards) => keep(id, { cards });
