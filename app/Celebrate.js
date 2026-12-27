// Watches the journey for new badges and a growing streak, and shows a small message.
import { useEffect, useState } from 'react';
import { AccessibilityInfo, AppState, Pressable, Text, View } from 'react-native';
import { BADGES, dayName, deserved } from './core/journey';
import { Mascot } from './Mascot';
import { Prop } from './Prop';
import { Medal } from './Medal';
import { useName } from './useName';
import { certificateKey } from './Certificate';
import { standing } from './core/certificates';
import { certifiable } from './path';
import { useWay } from './useWay';
import { planReminders } from './reminders';
import { sound } from './sounds';
import { calledOf } from './core/names';
import { everybody, useStored } from './store';
import { hasChallenge } from './practice';
import { useJourney } from './useJourney';

export function Celebrate({ c, top, width, onPress }) {
  const { journey, change, streak, points, today: today_, rank } = useJourney(), [progress] = useStored('progress'), [settings] = useStored('settings'), [challenges] = useStored('challenges'), way = useWay(), { called, hi } = useName();
  const [queue, setQueue] = useState([]), today = dayName(new Date()), learnedToday = !!journey.days[today];
  const say = (m) => setQueue((q) => [...q, { ...m, text: called ? `${hi('Well done.')} ${m.text}` : m.text }]);

  useEffect(() => {
    const fresh = deserved(journey, progress, way.lessons.map((l) => ({ key: way.key(l.key), level: l.level, hard: hasChallenge(way, l.key) })), { challenges, need: settings.stars }).filter((id) => !journey.earned[id]);
    if (fresh.length === 0) return;
    change((j) => ({ ...j, earned: { ...j.earned, ...Object.fromEntries(fresh.map((id) => [id, today])) } }));
    if (fresh.length > 2) say({ medal: fresh[fresh.length - 1], title: `${fresh.length} new badges`, text: 'Tap to see them all.' });
    else fresh.forEach((id) => { const b = BADGES.find((x) => x.id === id); say({ medal: id, title: `New badge: ${b.name}`, text: b.how }); });
  }, [journey, progress, way, challenges, settings.stars]);
  // Certificates: the day is noted once, and stays.
  useEffect(() => {
    const got = standing(certifiable(way)[0], progress, certifiable(way)[1]).filter((x) => x.reached && !journey.certified[certificateKey(x.id, way)]);
    if (got.length === 0) return;
    change((j) => ({ ...j, certified: { ...j.certified, ...Object.fromEntries(got.map((x) => [certificateKey(x.id, way), today])) } }));
    const best = got[got.length - 1];
    say({ tune: 'perfect', medal: best.medal, title: `${best.name} certificate`, text: 'Tap to see it under your progress.' });
  }, [journey, progress, way]);
  // The goal for today, and a new rank.
  const reached = points > 0 && today_ >= settings.goal;
  useEffect(() => {
    if (!reached || journey.goalDay === today) return;
    change((j) => ({ ...j, goalDay: today }));
    say({ title: 'Goal reached', text: `${today_} points today.`, prop: 'chest' });
  }, [reached, today]);
  useEffect(() => {
    if (rank.number <= (journey.rank || 1)) return;
    change((j) => ({ ...j, rank: rank.number }));
    say({ title: `New rank: ${rank.name}`, text: `${points} points in all.`, prop: 'rocket' });
  }, [rank.number]);
  // The first learning of a day is worth a word, from the second day in a row on.
  useEffect(() => {
    if (!learnedToday || journey.cheered === today) return;
    change((j) => ({ ...j, cheered: today }));
    if (streak > 1) say({ title: `${streak} days in a row`, text: 'Your streak goes on. See you tomorrow.' });
  }, [learnedToday, today]);
  // Reminders are planned again whenever something changes that matters to them, and each
  // time the app is opened, so that the two weeks start anew.
  useEffect(() => {
    const plan = () => planReminders(everybody().map((p) => ({ on: p.settings.remind, minutes: p.settings.remindAt, days: p.journey.days, called: calledOf(p.learner) })));
    plan();
    const watch = AppState.addEventListener('change', (s) => { if (s === 'active') plan(); });
    return () => watch.remove();
  }, [settings.remind, settings.remindAt, learnedToday, called]);

  const now = queue[0];
  useEffect(() => {
    if (!now) return undefined;
    sound(now.tune || 'reward');
    AccessibilityInfo.announceForAccessibility(`${now.title}. ${now.text}`);
    const timer = setTimeout(() => setQueue((q) => q.slice(1)), 5000);
    return () => clearTimeout(timer);
  }, [now]);
  if (!now) return null;
  return (
    <View pointerEvents="box-none" style={{ position: 'absolute', top: top + 8, left: 0, right: 0, alignItems: 'center' }}>
      <Pressable onPress={() => { setQueue([]); onPress(); }} accessibilityRole="button" accessibilityLabel={`${now.title}. ${now.text}`}
        style={{ width: Math.min(width - 24, 460), flexDirection: 'row', alignItems: 'center', gap: 10, borderRadius: 20, padding: 10, backgroundColor: c.page, borderWidth: 2, borderColor: c.best, elevation: 8, shadowColor: '#000', shadowOpacity: 0.25, shadowRadius: 12, shadowOffset: { width: 0, height: 4 } }}>
        <Mascot key={`pico ${now.title}`} pose="cap" size={76} />
        <View style={{ flex: 1 }}>
          <Text style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{now.title}</Text>
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{now.text}</Text>
        </View>
        {now.medal ? <Medal id={now.medal} size={60} /> : <Prop key={`prop ${now.title}`} name={now.prop || 'fire'} size={68} />}
      </Pressable>
    </View>
  );
}
