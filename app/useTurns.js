// Which "Your turn" the learner has earned. See core/turns.js.
import { CONCEPTS } from './concepts';
import { openTurns } from './core/turns';
import { number } from './classes';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { useWay } from './useWay';

export function useTurns() {
  const way = useWay(), { journey } = useJourney(), [progress] = useStored('progress'), [{ projects }] = useStored('lab');
  if (number(way.grade) >= 0 && number(way.grade) < 5) return []; // the Lab is too much to read for the youngest
  const lessons = way.lessons.map((l) => ({ key: way.key(l.key), level: l.level, ideas: CONCEPTS[way.key(l.key)].length }));
  return openTurns({ lessons, start: way.start }, journey.heard, progress, projects.map((p) => p.kind));
}
