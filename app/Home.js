// The home screen: a page for today, then a page for each level with its lessons (see Pager.js).
import { APP } from './core/names';
import { createContext, useContext, useEffect, useRef, useState } from 'react';
import { Pressable, Text, View, useWindowDimensions } from 'react-native';
import { Pager } from './Pager';
import { Icon, Mascot, OnScreen } from './Mascot';
import { Prop, hasProp } from './Prop';
import { passed } from './path';
import { inQuiz } from './core/journey';
import { enough, lockedOf, needOf, starsOf, starsText } from './core/stars';
import { baseOf, gradeOf, choiceName } from './classes';
import { useName } from './useName';
import { Avatar } from './Avatar';
import { useTurns } from './useTurns';
import { useWay } from './useWay';
import { useStored } from './store';
import { CONCEPTS } from './concepts';
import { useJourney } from './useJourney';
import { Bookmarks, lessonShare, overall } from './Progress';
import { Bar, Rise } from './Motion';

// Tells its children whenever the list has been scrolled, so that each can see if it is in view.
const Scrolled = createContext(null);
function useInView() {
  const ref = useRef(null), scrolled = useContext(Scrolled), here = useContext(OnScreen), { height } = useWindowDimensions(), [seen, setSeen] = useState(false);
  useEffect(() => {
    const look = () => { if (ref.current) ref.current.measureInWindow((x, y, w, h) => setSeen(h > 0 && y < height - 40 && y + h > 40)); };
    const first = setTimeout(look, 400); // once the screen has come to rest
    scrolled.add(look);
    return () => { clearTimeout(first); scrolled.delete(look); };
  }, [height, here]);
  return [ref, seen];
}

// A lesson is done when its quiz has the stars that the next lesson asks for, and it stays done:
// reading it again, or a weaker quiz later, does not take that away. `again` says where it is being
// read once more, `hard` is the best score of its challenge quiz, and `lockedBy` names the lesson that
// has to get its stars first.
const STARS = ['☆☆☆', '★☆☆', '★★☆', '★★★'];
function Card({ lesson, best, going, far = 0, next, skipped, again, need = 1, hard, lockedBy, open, c }) {
  const stars = starsOf(best), done = enough(best, need), [ref, seen] = useInView(), wants = need === 1 ? '1 star' : `${need} stars`;
  const state = lockedBy ? `Locked: needs ${wants} in "${lockedBy}"` : best ? `${done ? '✓ Done · ' : ''}${STARS[stars]} · quiz ${best.right} of ${best.of}${done ? '' : ` · needs ${wants}`}` : going || far > 0 ? 'In progress' : next ? 'Up next' : skipped ? 'You may skip this one' : null;
  const said = lockedBy ? state : best ? `${done ? 'Done, ' : ''}${starsText(stars)}, quiz ${best.right} of ${best.of}${done ? '' : `, needs ${wants}`}` : state;
  return (
    <Pressable ref={ref} onPress={() => open(lesson.key)} disabled={!!lockedBy} accessibilityRole="button" accessibilityState={{ disabled: !!lockedBy }} accessibilityLabel={`${lesson.name}. ${lesson.kind ? `${lesson.kind}. ` : ''}${lesson.about}${said ? ` ${said}.` : ''}${hard ? ` Challenge quiz ${hard.right} of ${hard.of}.` : ''}${best && again ? ` ${again}.` : ''}`}
      style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, marginTop: 10, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, borderWidth: 2, borderColor: next ? c.accent : c.panel, opacity: lockedBy ? 0.55 : pressed ? 0.85 : 1, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
      <View style={{ width: 88, alignSelf: 'stretch', minHeight: 88, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
        {hasProp(lesson.key) ? <Prop name={lesson.key} size={82} rounds={2} still={!seen} /> : <Mascot pose={lesson.pose || (lesson.key === 'school' ? 'read' : 'point')} size={80} />}
      </View>
      <View style={{ flex: 1, paddingVertical: 7, paddingRight: 12 }}>
        {!!(state || lesson.kind) && <Text style={{ color: done ? c.best : next ? c.accent : c.soft, fontSize: 13, fontWeight: '700' }}>{state || lesson.kind}</Text>}
        <Text numberOfLines={2} style={{ color: c.ink, fontSize: 18, lineHeight: 22, fontWeight: '800' }}>{lesson.name}</Text>
        <Text numberOfLines={2} style={{ color: c.soft, fontSize: 14, lineHeight: 18, marginTop: 1 }}>{lesson.about}</Text>
        {!!hard && <Text style={{ color: c.ink, fontSize: 13, lineHeight: 17, fontWeight: '700', marginTop: 3 }}>Challenge quiz {hard.right} of {hard.of}</Text>}
        {!!best && !!again && <Text style={{ color: c.accent, fontSize: 13, lineHeight: 17, fontWeight: '700', marginTop: 3 }}>{again}</Text>}
        {far > 0 && !best && !lockedBy && <View style={{ marginTop: 7 }}><Bar value={far} c={c} height={7} back={c.line} /></View>}
      </View>
    </Pressable>
  );
}

export function Home({ c, width, bottom, open, started, openSettings, openProgress, openMix, openWelcome, openProfiles, entered }) {
  const many = useStored('profiles')[0].list.length > 1;
  const way = useWay(), [learner] = useStored('learner'), { called } = useName();
  const [progress] = useStored('progress'), watchers = useRef(new Set()).current, wait = useRef(null);
  const moved = () => { clearTimeout(wait.current); wait.current = setTimeout(() => watchers.forEach((look) => look()), 90); };
  const { journey, streak, points, today, rank } = useJourney(), [{ goal, stars }] = useStored('settings'), [challenges] = useStored('challenges'), all = overall(way, journey, progress), badges = Object.keys(journey.earned).length;
  // Only worth continuing if the ideas were left in the middle.
  const last = journey.last && gradeOf(journey.last.lesson) === way.grade && CONCEPTS[journey.last.lesson] && journey.last.idea > 0 && journey.last.idea < CONCEPTS[journey.last.lesson].length - 1 ? journey.last : null;
  const quiz = !!last && inQuiz(journey, baseOf(last.lesson)); // it was left while its quiz was open
  // What comes next is the first lesson without the stars that are asked for. What follows it is locked
  // until then, except lessons that were taken before (see core/stars.js).
  const order = way.lessons, need = needOf(stars), { locked, gate } = lockedOf(order.map((l) => ({ key: way.key(l.key) })), progress, need, way.start);
  const open_ = (l) => !enough(progress[way.key(l.key)], need), next = (gate && order.find((l) => way.key(l.key) === gate.key)) || order.find(open_);
  const missed = journey.missed.filter((m) => gradeOf(m.lesson) === way.grade).length;
  // Where a lesson is being gone through once more: at one of its ideas, or in its quiz.
  const again = (lesson) => { const at = (journey.places || {})[way.key(lesson.key)], ideas = CONCEPTS[way.key(lesson.key)]; return inQuiz(journey, lesson.key) ? 'Taking the quiz again' : at && ideas && at.idea < ideas.length && (at.idea > 0 || at.line > 0) ? `Reading it again: idea ${at.idea + 1} of ${ideas.length}` : null; };
  const card = (lesson) => <Card key={lesson.key} lesson={lesson} need={need} hard={challenges.best[way.key(lesson.key)]} lockedBy={locked.has(way.key(lesson.key)) && next ? next.name : null} again={again(lesson)} best={progress[way.key(lesson.key)]} going={started.includes(way.key(lesson.key))} far={lessonShare(way.key(lesson.key), journey, progress)} next={lesson === next} skipped={order.indexOf(lesson) >= 0 && order.indexOf(lesson) < way.start} open={open} c={c} />;
  const turns = useTurns();
  const done = order.filter((l) => enough(progress[way.key(l.key)], need)).length;
  const { width: across, height: tall } = useWindowDimensions(), wide = across >= 640 && across > tall;
  // One page for today, one for each level, and one for what was saved or comes later: moved sideways, not scrolled.
  const levels = way.levels.map((level, i) => ({ level, i, lessons: order.filter((l) => l.level === i) })).filter((l) => l.lessons.length > 0);
  const pages = [['today', 'Today', 'Today'], ...levels.map(({ level, i }) => [`level${i}`, i === 0 ? 'Start' : `Level ${i}`, level.name]),
    ...(way.later.length > 0 ? [['later', 'Later', `${way.later.length} lessons for higher classes`]] : []), ...(journey.marks.length > 0 ? [['saved', 'Saved', 'Bookmarks']] : [])];
  const [wanted, setPage] = useState('today'), page = pages.some(([key]) => key === wanted) ? wanted : 'today';
  const cols = wide ? (across >= 840 ? 3 : 2) : 1;
  const box = (key, inside, share = cols) => <View key={key} style={{ width: `${100 / share}%`, paddingHorizontal: wide ? 6 : 0 }}>{inside}</View>;
  const heading = (name, about) => (
    <View style={{ width: '100%', paddingHorizontal: wide ? 6 : 0, marginTop: 8 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>{name}</Text>
      {!!about && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{about}</Text>}
    </View>
  );
  const shown = levels.find(({ i }) => page === `level${i}`);
  return (
    <Scrolled.Provider value={watchers}>
    <View style={{ flex: 1 }}>
      <View style={{ width, alignSelf: 'center', paddingHorizontal: 16, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: wide ? 6 : 14, marginBottom: 6 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, flexShrink: 1 }}>
          <Mascot pose="point" size={wide ? 44 : 56} />
          <Text accessibilityRole="header" style={{ color: c.ink, flexShrink: 1, fontSize: width < 440 ? 24 : 30, lineHeight: width < 440 ? 28 : 34, fontWeight: '800' }}>{APP}</Text>
        </View>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          {many && <Pressable onPress={openProfiles} accessibilityRole="button" accessibilityLabel="Switch profile" style={{ minHeight: 44, borderRadius: 22, paddingLeft: 4, paddingRight: 12, flexDirection: 'row', alignItems: 'center', gap: 6, backgroundColor: c.panel }}><Avatar learner={learner} size={36} /><Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Switch</Text></Pressable>}
          <Pressable onPress={openSettings} accessibilityRole="button" style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, flexDirection: 'row', alignItems: 'center', gap: 7, backgroundColor: c.panel }}>
            <Icon name="settings" size={22} />
            <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Settings</Text>
          </Pressable>
        </View>
      </View>
      <Pager pages={pages} page={page} onPage={(to) => { setPage(to); moved(); }} c={c} bottom={bottom} row onScroll={moved} words={['The page before', 'The next page']} inner={{ width: wide ? '100%' : width, alignSelf: 'center', paddingHorizontal: wide ? 10 : 16 }}>
        {page === 'today' && <>
          {box('hello', <>
            {!!called && <Text style={{ color: c.ink, fontSize: 20, lineHeight: 26, fontWeight: '800', marginTop: 6 }}>{Object.keys(journey.days).length ? 'Welcome back' : 'Hello'}, {called}!</Text>}
            <Text style={{ color: c.soft, fontSize: 16, lineHeight: 22, marginTop: 4 }}>
              {way.easy ? 'Find out how machines learn!' : 'Learn how AI learns. Small models train on this device while you watch every step.'}
            </Text>
            {!!learner.level && (
              <Pressable onPress={openWelcome} accessibilityRole="button" accessibilityLabel={`${choiceName(learner)}. Change it`} style={{ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 16, marginTop: 8, flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: c.pop }}>
                <Text style={{ color: c.onPop, fontSize: 16, fontWeight: '800' }}>{choiceName(learner)}</Text><Text style={{ color: c.onPop, fontSize: 14, fontWeight: '600' }}>Change</Text>
              </Pressable>
            )}
            <Rise when={entered} delay={60}><Pressable onPress={openProgress} accessibilityRole="button" accessibilityLabel={`Your progress: ${Math.floor(all * 100)} percent, ${done} of ${order.length} lessons done, ${streak} days in a row, ${badges} badges`}
              style={{ borderRadius: 18, backgroundColor: c.panel, padding: 14, marginTop: 12, gap: 9 }}>
              <View style={{ flexDirection: 'row', alignItems: 'baseline', justifyContent: 'space-between' }}>
                <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>Your progress: {Math.floor(all * 100)}%</Text>
                <Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>See all ›</Text>
              </View>
              <Bar value={all} c={c} height={12} back={c.line} />
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{done} of {order.length} lessons done  ·  {streak} day streak  ·  {badges} {badges === 1 ? 'badge' : 'badges'}  ·  {points.toLocaleString()} points, {rank.name}</Text>
              <View>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginBottom: 4 }}><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{today >= goal ? `Goal for today reached${called ? `, ${called}` : ''}` : 'Goal for today'}</Text><Text style={{ color: c.soft, fontSize: 14 }}>{today} of {goal} points</Text></View>
                <Bar value={Math.min(1, today / goal)} c={c} colour={c.bar} back={c.line} />
              </View>
            </Pressable></Rise>
          </>, wide ? 2 : 1)}
          {box('go', <>
            {last && (
              <Pressable onPress={() => (quiz ? open(baseOf(last.lesson)) : open(baseOf(last.lesson), last.idea))} accessibilityRole="button" style={{ borderRadius: 16, backgroundColor: c.accent, paddingHorizontal: 16, paddingVertical: 11, marginTop: 12 }}>
                <Text style={{ color: c.onAccent, fontSize: 13, fontWeight: '700' }}>Continue where you left off{called ? `, ${called}` : ''}</Text>
                <Text style={{ color: c.onAccent, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{[...order, ...way.later].find((l) => l.key === baseOf(last.lesson)).name}, {quiz ? 'the quiz' : `idea ${last.idea + 1}`}</Text>
              </Pressable>
            )}
            {next ? card(next) : <Text style={{ color: c.ink, fontSize: 17, lineHeight: 24, fontWeight: '700', marginTop: 14 }}>Every lesson is done. Well done{called ? `, ${called}` : ''}!</Text>}
            {Object.keys(progress).some((l) => gradeOf(l) === way.grade) && (
              <Pressable onPress={openMix} accessibilityRole="button" style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 16, backgroundColor: c.heroCard, paddingHorizontal: 14, paddingVertical: 8, marginTop: 12, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
                <Prop name="mix" size={56} />
                <View style={{ flex: 1 }}>
                  <Text style={{ color: '#ffffff', fontSize: 18, lineHeight: 23, fontWeight: '800' }}>Daily mix</Text>
                  <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 19 }}>{missed ? `Questions from all your lessons, with some you missed before. ${missed} on the list.` : 'Questions from all lessons you have practised.'}</Text>
                </View>
              </Pressable>
            )}
            <Pressable onPress={() => setPage(pages[1][0])} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', marginTop: 6 }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>All lessons, level by level ›</Text></Pressable>
          </>, wide ? 2 : 1)}
        </>}
        {shown && <>
          {heading(shown.level.name, !wide && shown.level.about)}
          {shown.lessons.map((l) => box(l.key, card(l)))}
          {turns.filter((t) => t.level === shown.i).map((t) => box(t.kind, <Card lesson={{ key: 'lab', name: t.name, kind: 'Your turn', about: t.about }} open={open} c={c} />))}
          <Text style={{ width: '100%', paddingHorizontal: wide ? 6 : 0, color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>{need === 0 ? 'Every lesson is open. A lesson is done when its quiz was taken.' : `A lesson is done with ${need === 1 ? 'one star' : need === 2 ? 'two stars' : 'three stars'} in its quiz, and then the next one opens. One star is more than a third right, two are more than two thirds, three are all. Settings, Goals changes how many are needed.`}</Text>
        </>}
        {page === 'later' && <>
          {heading('For higher classes', 'These lessons come later. You may open any of them now.')}
          {way.later.map((l) => box(l.key, card(l)))}
        </>}
        {page === 'saved' && <View style={{ width: '100%', marginTop: 8 }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>Bookmarks</Text>
          <Bookmarks c={c} open={open} most={5} />
          {journey.marks.length > 5 && <Pressable onPress={openProgress} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>All {journey.marks.length} bookmarks ›</Text></Pressable>}
        </View>}
      </Pager>
    </View>
    </Scrolled.Provider>
  );
}
