// The learner's way through the app: the lessons, words and tabs for their class. See classes/index.js.
import { useMemo } from 'react';
import { wayFor } from './path';
import { useStored } from './store';

export function useWay() {
  const [learner] = useStored('learner');
  return useMemo(() => wayFor(learner), [learner]);
}
