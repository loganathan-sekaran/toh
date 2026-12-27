import { useEffect, useState } from 'react';
import { inQuiz } from './core/journey';
import { useJourney } from './useJourney';

// The tab of a lesson that is open. A lesson that was left while its quiz was open comes back with the
// quiz, also after the app was closed. When that quiz was finished, it opens with its ideas again.
export function useLessonTab(lesson, jump) {
  const { journey, keepQuiz } = useJourney(), [tab, show] = useState(() => (inQuiz(journey, lesson) ? 'quiz' : 'ideas'));
  const setTab = (key) => { show(key); keepQuiz(lesson, key === 'quiz'); };
  useEffect(() => { if (jump) setTab('ideas'); }, [jump]);
  return [tab, setTab, () => keepQuiz(lesson, false)];
}
