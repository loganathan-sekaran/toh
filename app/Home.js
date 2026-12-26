// The home screen: a path of levels, each with its lessons.
import { createContext, useContext, useEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { Icon, Mascot, OnScreen } from './Mascot';
import { Prop, hasProp } from './Prop';
import { LESSONS, LEVELS, passed } from './path';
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

const LAB = { key: 'lab', name: 'The Lab: make your own', kind: 'Your turn', about: 'Draw, type or build your own examples, and be led to a working model in seven steps.' };

function Card({ lesson, best, going, far = 0, next, open, c }) {
  const done = passed(best), [ref, seen] = useInView();
  const state = done ? '✓ Done' : best ? `Best quiz: ${best.right} of ${best.of}` : going || far > 0 ? 'In progress' : next ? 'Up next' : null;
  return (
    <Pressable ref={ref} onPress={() => open(lesson.key)} accessibilityRole="button" accessibilityLabel={`${lesson.name}. ${lesson.kind}. ${lesson.about}${state ? ` ${state.replace('✓ ', '')}.` : ''}`}
      style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 14, marginTop: 12, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, borderWidth: 2, borderColor: next ? c.accent : c.panel, opacity: pressed ? 0.85 : 1, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
      <View style={{ width: 108, alignSelf: 'stretch', minHeight: 108, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
        {hasProp(lesson.key) ? <Prop name={lesson.key} size={100} rounds={2} still={!seen} /> : <Mascot pose="point" size={98} />}
      </View>
      <View style={{ flex: 1, paddingVertical: 10, paddingRight: 12 }}>
        <Text style={{ color: done ? c.best : next ? c.accent : c.soft, fontSize: 13, fontWeight: '700' }}>{state || lesson.kind}</Text>
        <Text style={{ color: c.ink, fontSize: 19, lineHeight: 24, fontWeight: '800' }}>{lesson.name}</Text>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20, marginTop: 2 }}>{lesson.about}</Text>
        {far > 0 && !done && <View style={{ marginTop: 7 }}><Bar value={far} c={c} height={7} back={c.line} /></View>}
      </View>
    </Pressable>
  );
}

export function Home({ c, width, bottom, open, started, openSettings, openProgress, openMix, entered }) {
  const [progress] = useStored('progress'), watchers = useRef(new Set()).current, wait = useRef(null);
  const moved = () => { clearTimeout(wait.current); wait.current = setTimeout(() => watchers.forEach((look) => look()), 90); };
  const { journey, streak, points, today, rank } = useJourney(), [{ goal }] = useStored('settings'), all = overall(journey, progress), badges = Object.keys(journey.earned).length;
  // Only worth continuing if the ideas were left in the middle.
  const last = journey.last && CONCEPTS[journey.last.lesson] && journey.last.idea > 0 && journey.last.idea < CONCEPTS[journey.last.lesson].length - 1 ? journey.last : null;
  const order = LESSONS, next = order.find((l) => !passed(progress[l.key]));
  const done = order.filter((l) => passed(progress[l.key])).length;
  return (
    <Scrolled.Provider value={watchers}>
    <ScrollView onScroll={moved} scrollEventThrottle={100} contentContainerStyle={{ width, alignSelf: 'center', paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: 20 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
          <Mascot pose="point" size={width < 380 ? 60 : 76} />
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: width < 380 ? 27 : 34, lineHeight: 38, fontWeight: '800' }}>AI Tutor</Text>
        </View>
        <Pressable onPress={openSettings} accessibilityRole="button" style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, flexDirection: 'row', alignItems: 'center', gap: 7, backgroundColor: c.panel }}>
          <Icon name="settings" size={22} />
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Settings</Text>
        </Pressable>
      </View>
      <Text style={{ color: c.soft, fontSize: 16, lineHeight: 23, marginTop: 6 }}>
        Learn how AI learns. Small models train on this device while you watch every step. Follow the path, or open any lesson you like.
      </Text>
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
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginBottom: 4 }}><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{today >= goal ? 'Goal for today reached' : 'Goal for today'}</Text><Text style={{ color: c.soft, fontSize: 14 }}>{today} of {goal} points</Text></View>
          <Bar value={Math.min(1, today / goal)} c={c} colour="#7a5cff" back={c.line} />
        </View>
      </Pressable></Rise>
      {Object.keys(progress).length > 0 && (
        <Pressable onPress={openMix} accessibilityRole="button" style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 16, backgroundColor: '#5b3fd6', paddingHorizontal: 14, paddingVertical: 10, marginTop: 12, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
          <Prop name="mix" size={62} />
          <View style={{ flex: 1 }}>
            <Text style={{ color: '#ffffff', fontSize: 18, lineHeight: 23, fontWeight: '800' }}>Daily mix</Text>
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 19 }}>{journey.missed.length ? `Six questions, with some you missed before. ${journey.missed.length} on the list.` : 'Six questions from all lessons you have practised.'}</Text>
          </View>
        </Pressable>
      )}
      {last && (
        <Pressable onPress={() => open(last.lesson, last.idea)} accessibilityRole="button" style={{ borderRadius: 16, backgroundColor: c.accent, paddingHorizontal: 16, paddingVertical: 11, marginTop: 12 }}>
          <Text style={{ color: c.onAccent, fontSize: 13, fontWeight: '700' }}>Continue where you left off</Text>
          <Text style={{ color: c.onAccent, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{order.find((l) => l.key === last.lesson).name}, idea {last.idea + 1}</Text>
        </Pressable>
      )}
      {journey.marks.length > 0 && (
        <View style={{ marginTop: 18 }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>Bookmarks</Text>
          <Bookmarks c={c} open={open} most={3} />
          {journey.marks.length > 3 && <Pressable onPress={openProgress} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>All {journey.marks.length} bookmarks ›</Text></Pressable>}
        </View>
      )}
      <Rise when={entered} delay={140}><Card lesson={LAB} open={open} c={c} /></Rise>
      {LEVELS.map((level, i) => {
        const lessons = order.filter((l) => l.level === i);
        if (lessons.length === 0) return null;
        return (
          <Rise key={level.name} when={entered} delay={220 + 80 * Math.min(i, 2)} style={{ marginTop: 24 }}>
            <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>{level.name}</Text>
            <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{level.about}</Text>
            {lessons.map((lesson) => <Card key={lesson.key} lesson={lesson} best={progress[lesson.key]} going={started.includes(lesson.key)} far={lessonShare(lesson.key, journey, progress)} next={lesson === next} open={open} c={c} />)}
          </Rise>
        );
      })}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 14 }}>A lesson is done when you get at least 5 of 6 right in its quiz.</Text>
    </ScrollView>
    </Scrolled.Provider>
  );
}
