// The stored journey and the ways to change it. See core/journey.js.
import { useCallback, useMemo } from 'react';
import { dayName, sameMark, streak, toggleMark } from './core/journey';
import { useStored } from './store';

export function useJourney() {
  const [journey, change] = useStored('journey');
  // Something was really learned: an idea walk finished, a quiz done, a model trained.
  const learned = useCallback(() => change((j) => { const day = dayName(new Date()); return { ...j, days: { ...j.days, [day]: (j.days[day] || 0) + 1 } }; }), [change]);
  // An idea was opened. Keeps the furthest one for the progress, and the latest for "continue".
  const heard = useCallback((lesson, idea) => change((j) => ({ ...j, heard: { ...j.heard, [lesson]: Math.max(j.heard[lesson] || 0, idea + 1) }, last: { lesson, idea } })), [change]);
  const mark = useCallback((lesson, idea) => change((j) => ({ ...j, marks: toggleMark(j.marks, { lesson, idea }) })), [change]);
  const made = useCallback(() => change((j) => (j.made ? j : { ...j, made: true })), [change]);
  return useMemo(() => ({
    journey, change, learned, heard, mark, made, streak: streak(journey.days, new Date()),
    isMarked: (lesson, idea) => journey.marks.some((m) => sameMark(m, { lesson, idea })),
  }), [journey]);
}
