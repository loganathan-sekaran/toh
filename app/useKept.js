// Something a learner typed or set in a lesson: a sentence, a question, the settings of a model. It is
// there again when the lesson is opened another time, also after the app was closed. Use it like
// useState, with a name of its own. The training of a model is not kept: it is quickly done again.
import { useCallback } from 'react';
import { peek, useStored } from './store';

export function useKept(name, first) {
  const [tries, change] = useStored('tries'), kept = tries.kept[name];
  // settings are laid over the first ones, so that one that is new in the app has its value
  const over = (value) => (value === undefined ? first : first && typeof first === 'object' && !Array.isArray(first) ? { ...first, ...value } : value);
  const set = useCallback((next) => change((all) => ({ ...all, kept: { ...all.kept, [name]: typeof next === 'function' ? next(over(peek('tries').kept[name])) : next } })), [name, first]);
  return [over(kept), set];
}
