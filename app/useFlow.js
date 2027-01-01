// How one lesson stands in its fixed order: the lesson, its training, its quiz, its labs, and then what goes deeper
// (see core/flow.js). `lesson` is the lesson's own key, the same in every class.
import { CONCEPTS } from './concepts';
import { flowOf } from './core/flow';
import { testingOn } from './core/edition';
import { askedOf } from './core/stars';
import { labsOf } from './labs';
import { wasTrained } from './core/owed';
import { trains } from './path';
import { hasChallenge } from './practice';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { useWay } from './useWay';

export function useFlow(lesson) {
  const way = useWay(), key = way.key(lesson), { journey } = useJourney();
  const [progress] = useStored('progress'), [settings] = useStored('settings'), [reads] = useStored('reads'), [labs] = useStored('labs'), [challenges] = useStored('challenges');
  const ideas = CONCEPTS[key] || [];
  // Read to its end: marked when the last idea was read, and taken as read where its quiz was taken
  // or all its ideas were heard before this was kept.
  const read = !!reads.done[lesson] || !!progress[key] || (ideas.length > 0 && (journey.heard[key] || 0) >= ideas.length) || ideas.length === 0;
  return flowOf({ read, trains: trains(lesson), trained: wasTrained(journey, lesson), quiz: progress[key], need: askedOf(settings), free: testingOn(settings), labs: way.easy ? [] : labsOf(lesson), labBest: labs.best, challenge: hasChallenge(way, lesson), challengeBest: challenges.best[key] });
}
