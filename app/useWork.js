// The work in one lab, kept with the learner's labs until it is begun afresh (see core/work.js). It is
// there again after leaving the lab, after its result, and after the app was closed.
import { begun, put, redo, undo, usable } from './core/work';
import { peek, useStored } from './store';

// Forgets the work of a lab, so that it begins as at the first time.
export const forget = (change, id) => change((all) => { const drafts = { ...all.drafts }; delete drafts[id]; return { ...all, drafts }; });

export function useWork(id, first) {
  const [labs, change] = useStored('labs'), kept = (labs.drafts || {})[id], work = usable(kept, first) ? kept : begun(first);
  const set = (step) => change((all) => { const old = (all.drafts || {})[id]; return { ...all, drafts: { ...all.drafts, [id]: step(usable(old, first) ? old : begun(first)) } }; });
  return {
    now: work.now,
    put: (part, key) => set((w) => put(w, { ...w.now, ...part }, key)),
    undo: () => set(undo), redo: () => set(redo),
    // beginning again is a step like any other, so that it can be taken back
    restart: () => set((w) => put(w, first)),
    canUndo: work.past.length > 0, canRedo: work.future.length > 0, changed: JSON.stringify(work.now) !== JSON.stringify(first),
  };
}
// The cards of a lab as far as they were answered: read once, when the lab is opened.
export const cardsOf = (id) => { const kept = (peek('labs').drafts || {})[id]; return kept && kept.cards ? kept.cards : null; };
export const keepCards = (change, id, cards) => change((all) => ({ ...all, drafts: { ...all.drafts, [id]: { cards } } }));
