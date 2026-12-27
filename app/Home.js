// The home screen: a path of levels, each with its lessons.
import { APP } from './core/names';
import { createContext, useContext, useEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { Icon, Mascot, OnScreen } from './Mascot';
import { Prop, hasProp } from './Prop';
import { passed } from './path';
import { baseOf, gradeOf, choiceName } from './classes';
import { useName } from './useName';
import { Avatar } from './Avatar';
import { useTurns } from './useTurns';
import { useWay } from './useWay';
import { useStored } from './store';
import { CONCEPTS } from './concepts';
import { useJourney } from './useJourney';
import { Bookmarks, Week, lessonShare, overall } from './Progress';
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

function Card({ lesson, best, going, far = 0, next, skipped, open, c }) {
  const done = passed(best), [ref, seen] = useInView();
  const state = done ? '✓ Done' : best ? `Best quiz: ${best.right} of ${best.of}` : going || far > 0 ? 'In progress' : next ? 'Up next' : skipped ? 'You may skip this one' : null;
  return (
    <Pressable ref={ref} onPress={() => open(lesson.key)} accessibilityRole="button" accessibilityLabel={`${lesson.name}. ${lesson.kind ? `${lesson.kind}. ` : ''}${lesson.about}${state ? ` ${state.replace('✓ ', '')}.` : ''}`}
      style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 14, marginTop: 12, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, borderWidth: 2, borderColor: next ? c.accent : c.panel, opacity: pressed ? 0.85 : 1, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
      <View style={{ width: 108, alignSelf: 'stretch', minHeight: 108, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
        {hasProp(lesson.key) ? <Prop name={lesson.key} size={100} rounds={2} still={!seen} /> : <Mascot pose={lesson.pose || (lesson.key === 'school' ? 'read' : 'point')} size={98} />}
      </View>
      <View style={{ flex: 1, paddingVertical: 10, paddingRight: 12 }}>
        {!!(state || lesson.kind) && <Text style={{ color: done ? c.best : next ? c.accent : c.soft, fontSize: 13, fontWeight: '700' }}>{state || lesson.kind}</Text>}
        <Text style={{ color: c.ink, fontSize: 19, lineHeight: 24, fontWeight: '800' }}>{lesson.name}</Text>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20, marginTop: 2 }}>{lesson.about}</Text>
        {far > 0 && !done && <View style={{ marginTop: 7 }}><Bar value={far} c={c} height={7} back={c.line} /></View>}
      </View>
    </Pressable>
  );
}

export function Home({ c, width, bottom, open, started, openSettings, openProgress, openMix, openWelcome, openProfiles, entered }) {
  const many = useStored('profiles')[0].list.length > 1;
  const way = useWay(), [learner] = useStored('learner'), { called, hi } = useName(), [more, setMore] = useState(false);
  const [progress] = useStored('progress'), watchers = useRef(new Set()).current, wait = useRef(null);
  const moved = () => { clearTimeout(wait.current); wait.current = setTimeout(() => watchers.forEach((look) => look()), 90); };
  const { journey, streak, points, today, rank } = useJourney(), [{ goal }] = useStored('settings'), all = overall(way, journey, progress), badges = Object.keys(journey.earned).length;
  // Only worth continuing if the ideas were left in the middle.
  const last = journey.last && gradeOf(journey.last.lesson) === way.grade && CONCEPTS[journey.last.lesson] && journey.last.idea > 0 && journey.last.idea < CONCEPTS[journey.last.lesson].length - 1 ? journey.last : null;
  const order = way.lessons, open_ = (l) => !passed(progress[way.key(l.key)]), next = order.slice(way.start).find(open_) || order.find(open_);
  const missed = journey.missed.filter((m) => gradeOf(m.lesson) === way.grade).length;
  const card = (lesson) => <Card key={lesson.key} lesson={lesson} best={progress[way.key(lesson.key)]} going={started.includes(way.key(lesson.key))} far={lessonShare(way.key(lesson.key), journey, progress)} next={lesson === next} skipped={order.indexOf(lesson) >= 0 && order.indexOf(lesson) < way.start} open={open} c={c} />;
  const turns = useTurns();
  const done = order.filter((l) => passed(progress[way.key(l.key)])).length;
  return (
    <Scrolled.Provider value={watchers}>
    <ScrollView onScroll={moved} scrollEventThrottle={100} contentContainerStyle={{ width, alignSelf: 'center', paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: 20 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, flexShrink: 1 }}>
          <Mascot pose="point" size={width < 380 ? 60 : 76} />
          <Text accessibilityRole="header" style={{ color: c.ink, flexShrink: 1, fontSize: width < 440 ? 25 : 34, lineHeight: width < 440 ? 29 : 38, fontWeight: '800' }}>{APP}</Text>
        </View>
        <Pressable onPress={openSettings} accessibilityRole="button" style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, flexDirection: 'row', alignItems: 'center', gap: 7, backgroundColor: c.panel }}>
          <Icon name="settings" size={22} />
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Settings</Text>
        </Pressable>
      </View>
      {(!!called || many) && (
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, marginTop: 8 }}>
          {many && <Avatar learner={learner} size={44} />}
          <Text style={{ flex: 1, color: c.ink, fontSize: 20, lineHeight: 26, fontWeight: '800' }}>{Object.keys(journey.days).length ? 'Welcome back' : 'Hello'}{called ? `, ${called}` : ''}!</Text>
          {many && <Pressable onPress={openProfiles} accessibilityRole="button" accessibilityLabel="Switch profile" style={{ minHeight: 44, borderRadius: 22, paddingHorizontal: 14, justifyContent: 'center', backgroundColor: c.panel }}><Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Switch</Text></Pressable>}
        </View>
      )}
      <Text style={{ color: c.soft, fontSize: 16, lineHeight: 23, marginTop: 6 }}>
        {way.easy ? 'Find out how machines learn!' : 'Learn how AI learns. Small models train on this device while you watch every step. Follow the path, or open any lesson you like.'}
      </Text>
      {!!learner.level && (
        <Pressable onPress={openWelcome} accessibilityRole="button" accessibilityLabel={`${choiceName(learner)}. Change it`} style={{ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 16, marginTop: 8, flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: c.pop }}>
          <Text style={{ color: c.onPop, fontSize: 16, fontWeight: '800' }}>{choiceName(learner)}</Text><Text style={{ color: c.onPop, fontSize: 14, fontWeight: '600' }}>Change</Text>
        </Pressable>
      )}
      <Rise when={entered} delay={60}><Pressable onPress={openProgress} accessibilityRole="button" accessibilityLabel={`Your progress: ${Math.floor(all * 100)} percent, ${done} of ${order.length} lessons done, ${streak} days in a row, ${badges} badges`}
        style={{ borderRadius: 18, backgroundColor: c.panel, padding: 14, marginTop: 12, gap: 12 }}>
        <View style={{ flexDirection: 'row', alignItems: 'baseline', justifyContent: 'space-between' }}>
          <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>Your progress: {Math.floor(all * 100)}%</Text>
          <Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>See all ›</Text>
        </View>
        <Bar value={all} c={c} height={12} back={c.line} />
        <Text style={{ color: c.soft, fontSize: 14, marginTop: -6 }}>{done} of {order.length} lessons done</Text>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
          {[['streak', streak, 'day streak'], ['badges', badges, badges === 1 ? 'badge' : 'badges'], ['scores', points.toLocaleString(), rank.name]].map(([icon, n, word]) => (
            <View key={icon} style={{ flexDirection: 'row', alignItems: 'center', gap: 4 }}>
              {icon === 'streak' ? <Prop name="fire" size={30} rounds={n ? 8 : 0} style={{ opacity: n === 0 ? 0.35 : 1 }} /> : icon === 'badges' ? <Prop name="medal" size={30} rounds={n ? 2 : 0} style={{ opacity: n === 0 ? 0.35 : 1 }} /> : <Icon name={icon} size={30} style={{ opacity: n === 0 ? 0.35 : 1 }} />}
              <View><Text style={{ color: c.ink, fontSize: 17, lineHeight: 20, fontWeight: '800' }}>{n}</Text><Text style={{ color: c.soft, fontSize: 13, lineHeight: 16 }}>{word}</Text></View>
            </View>
          ))}
        </View>
        <Week days={journey.days} c={{ ...c, panel: c.page }} size={30} />
        <View>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginBottom: 4 }}><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{today >= goal ? `Goal for today reached${called ? `, ${called}` : ''}` : 'Goal for today'}</Text><Text style={{ color: c.soft, fontSize: 14 }}>{today} of {goal} points</Text></View>
          <Bar value={Math.min(1, today / goal)} c={c} colour={c.bar} back={c.line} />
        </View>
      </Pressable></Rise>
      {Object.keys(progress).some((l) => gradeOf(l) === way.grade) && (
        <Pressable onPress={openMix} accessibilityRole="button" style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 16, backgroundColor: c.heroCard, paddingHorizontal: 14, paddingVertical: 10, marginTop: 12, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
          <Prop name="mix" size={62} />
          <View style={{ flex: 1 }}>
            <Text style={{ color: '#ffffff', fontSize: 18, lineHeight: 23, fontWeight: '800' }}>Daily mix</Text>
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 19 }}>{missed ? `Questions from all your lessons, with some you missed before. ${missed} on the list.` : 'Questions from all lessons you have practised.'}</Text>
          </View>
        </Pressable>
      )}
      {last && (
        <Pressable onPress={() => open(baseOf(last.lesson), last.idea)} accessibilityRole="button" style={{ borderRadius: 16, backgroundColor: c.accent, paddingHorizontal: 16, paddingVertical: 11, marginTop: 12 }}>
          <Text style={{ color: c.onAccent, fontSize: 13, fontWeight: '700' }}>Continue where you left off{called ? `, ${called}` : ''}</Text>
          <Text style={{ color: c.onAccent, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{[...order, ...way.later].find((l) => l.key === baseOf(last.lesson)).name}, idea {last.idea + 1}</Text>
        </Pressable>
      )}
      {journey.marks.length > 0 && (
        <View style={{ marginTop: 18 }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>Bookmarks</Text>
          <Bookmarks c={c} open={open} most={3} />
          {journey.marks.length > 3 && <Pressable onPress={openProgress} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>All {journey.marks.length} bookmarks ›</Text></Pressable>}
        </View>
      )}
      {way.levels.map((level, i) => {
        const lessons = order.filter((l) => l.level === i);
        if (lessons.length === 0) return null;
        return (
          <Rise key={level.name} when={entered} delay={220 + 80 * Math.min(i, 2)} style={{ marginTop: 24 }}>
            <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>{level.name}</Text>
            {!!level.about && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{level.about}</Text>}
            {lessons.map(card)}
            {turns.filter((t) => t.level === i).map((t) => <Card key={t.kind} lesson={{ key: 'lab', name: t.name, kind: 'Your turn', about: t.about }} open={open} c={c} />)}
          </Rise>
        );
      })}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 14 }}>A lesson is done when its quiz is passed. One mistake is allowed.</Text>
      {way.later.length > 0 && (
        <View style={{ marginTop: 18 }}>
          <Pressable onPress={() => { setMore(!more); moved(); }} accessibilityRole="button" aria-expanded={more} style={{ minHeight: 52, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, justifyContent: 'center' }}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{more ? 'Hide' : 'Show'} {way.later.length} lessons for higher classes</Text>
          </Pressable>
          {more && way.later.map(card)}
        </View>
      )}
    </ScrollView>
    </Scrolled.Provider>
  );
}
