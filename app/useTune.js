// What a learner has reached with settings of their own, for one lesson: see core/tune.js. It is kept, so that it is still there
// the next day. `main` is the measure that counts, and `standard` the settings that the lesson begins with.
import { noted, told } from './core/tune';
import { useKept } from './useKept';

export function useTune(lesson, main, standard, names) {
  const [all, change] = useKept('tuned', {});
  return { ...told(lesson, main, all[lesson], names), note: (run) => change((old) => noted(old, lesson, main, standard, run)) };
}
