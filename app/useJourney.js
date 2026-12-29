// The stored journey and the ways to change it. See core/journey.js.
import { useCallback, useMemo } from 'react';
import { POINTS, firstTry, firstsOf, placed, unplaced, quizzing, answered, askKey, award, dayName, rank, sameMark, streak, toggleMark, total } from './core/journey';
import { sound } from './sounds';
import { peek, useStored } from './store';

const ideaKey = (lesson, idea) => `idea-${lesson}-${idea}`;
export function useJourney() {
  const [journey, change] = useStored('journey');
  // Something was really learned: an idea walk finished, a quiz done, a model trained.
  // `points` are earned with it. `once` names something that pays only once a day.
  const learned = useCallback((points = 0, once) => change((j) => { const day = dayName(new Date()); return award({ ...j, days: { ...j.days, [day]: (j.days[day] || 0) + 1 } }, points, day, once); }), [change]);
  // An idea was opened. Keeps the furthest one for the progress, and the latest for "continue".
  const heard = useCallback((lesson, idea) => change((j) => award({ ...j, heard: { ...j.heard, [lesson]: Math.max(j.heard[lesson] || 0, idea + 1) }, last: { lesson, idea } }, idea + 1 > (j.heard[lesson] || 0) ? POINTS.idea : 0, dayName(new Date()), ideaKey(lesson, idea))), [change]);
  // An idea was read to its end once more, on another day. That pays half.
  const reread = useCallback((lesson, idea) => change((j) => award(j.ever && j.ever[ideaKey(lesson, idea)] ? j : { ...j, ever: { ...j.ever, [ideaKey(lesson, idea)]: 1 } }, POINTS.idea, dayName(new Date()), ideaKey(lesson, idea))), [change]);
  // An answer to a question: points for a right one, and a wrong one is asked again another day.
  // `times` is 2 for a question of a challenge quiz, which pays double and is never asked again in the mix.
  // `retry` is a question that was missed a moment ago: it pays in full now, and still comes back in the mix.
  const answer = useCallback((from, right, times = 1, retry = false) => change((j) => award(times > 1 || retry ? j : { ...j, missed: answered(j.missed, from, right) }, right ? times * POINTS.right : 0, dayName(new Date()), askKey(from))), [change]);
  // How the very first run of a quiz or a lab went (see core/journey.js).
  // Gives back how often it was all right at the first try, and how many in a row, when that was so just now.
  const firstRun = useCallback((what, perfect, before) => {
    const old = peek('journey'), now = firstTry(old, what, perfect, before);
    if (now === old) return null;
    change((j) => firstTry(j, what, perfect, before));
    return now.firsts[what] === 1 ? { count: firstsOf(now), row: now.row.now } : null;
  }, [change]);
  const mark = useCallback((lesson, idea) => { if (!peek('journey').marks.some((m) => sameMark(m, { lesson, idea }))) sound('save'); change((j) => ({ ...j, marks: toggleMark(j.marks, { lesson, idea }) })); }, [change]);
  const keepPlace = useCallback((lesson, idea, line) => change((j) => placed(j, lesson, idea, line)), [change]);
  const dropPlace = useCallback((lesson) => change((j) => unplaced(j, lesson)), [change]);
  const keepQuiz = useCallback((lesson, on) => change((j) => quizzing(j, lesson, on)), [change]);
  const made = useCallback(() => change((j) => (j.made ? j : { ...j, made: true })), [change]);
  return useMemo(() => ({
    journey, change, learned, heard, reread, keepPlace, dropPlace, keepQuiz, answer, firstRun, mark, made, points: total(journey.points), today: journey.points[dayName(new Date())] || 0, rank: rank(total(journey.points)), streak: streak(journey.days, new Date()),
    isMarked: (lesson, idea) => journey.marks.some((m) => sameMark(m, { lesson, idea })),
  }), [journey]);
}
