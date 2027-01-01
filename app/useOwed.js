// What each lesson still asks for besides its quiz, and which lesson comes after one. The home screen, the quiz
// and the labs all ask here, so that none of them opens what another one keeps locked. See core/owed.js.
import { askedOf } from './core/stars';
import { owedOf, wasTrained } from './core/owed';
import { labsOf } from './labs';
import { nextOpen, trains } from './path';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { useWay } from './useWay';

export function useOwed() {
  const way = useWay(), { journey } = useJourney(), [labs] = useStored('labs'), [settings] = useStored('settings'), [progress] = useStored('progress');
  const need = askedOf(settings);
  // the youngest classes have no labs, and nothing is owed where no stars are asked for
  const owed = (lesson) => (need === 0 ? null : owedOf({ trains: trains(lesson), trained: wasTrained(journey, lesson), labs: way.easy ? [] : labsOf(lesson).map((lab) => lab.id), best: labs.best }));
  return { owed, next: (lesson) => nextOpen(way, lesson, progress, need, owed) };
}
