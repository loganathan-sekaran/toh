// The learner's name, for everything that speaks to them. `hi` puts it into a sentence.
import { useCallback } from 'react';
import { calledOf, withName } from './core/names';
import { useStored } from './store';

export function useName() {
  const [learner] = useStored('learner'), called = calledOf(learner);
  return { called, hi: useCallback((text) => withName(text, called), [called]) };
}
