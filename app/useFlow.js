// How one lesson stands in its fixed order: the lesson, its training, its quiz, its labs, and then what goes deeper
// (see core/flow.js). `lesson` is the lesson's own key, the same in every class.
import { CONCEPTS } from './concepts';
import { flowOf } from './core/flow';
import { testingOn } from './core/edition';
import { askedOf } from './core/stars';
import { labsOf } from './labs';
import { wasTrained } from './core/owed';
import { viewOf } from './core/kept';
import { stepOf } from './core/tune';
import { standardOf } from './core/standard';
import { trains } from './path';
import { hasChallenge } from './practice';
import { useStored } from './store';
import { useKept } from './useKept';
import { useJourney } from './useJourney';
import { useWay } from './useWay';

export function useFlow(lesson) {
  const way = useWay(), key = way.key(lesson), { journey } = useJourney();
  const [progress] = useStored('progress'), [settings] = useStored('settings'), [reads] = useStored('reads'), [labs] = useStored('labs'), [challenges] = useStored('challenges');
  const [begun] = useKept('begun', {}), [models] = useKept('models', {}), has = trains(lesson), trained = wasTrained(journey, lesson);
  const ideas = CONCEPTS[key] || [];
  // Read to its end: marked when the last idea was read, and taken as read where its quiz was taken
  // or all its ideas were heard before this was kept.
  const read = !!reads.done[lesson] || !!progress[key] || (ideas.length > 0 && (journey.heard[key] || 0) >= ideas.length) || ideas.length === 0;
  return flowOf({ read, trains: has, trained, prepares: !way.easy, prepared: !!begun[lesson], tune: has && !way.easy ? stepOf(lesson, viewOf(models, lesson, standardOf(lesson), standardOf(lesson)), trained) : null, quiz: progress[key], need: askedOf(settings), free: testingOn(settings), labs: way.easy ? [] : labsOf(lesson), labBest: labs.best, challenge: hasChallenge(way, lesson), challengeBest: challenges.best[key] });
}
