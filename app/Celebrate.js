// Watches the journey for new badges, certificates, ranks, goals and a growing streak, and celebrates
// each on a screen of its own.
import { useEffect, useState } from 'react';
import { AccessibilityInfo, AppState, Text, View } from 'react-native';
import { Button } from './ui';
import { useCalm } from './calm';
import { labsOf } from './labs';
import { BADGES, dayName, deserved } from './core/journey';
import { Icon, Mascot } from './Mascot';
import { Beat } from './Counters';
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
  const { journey, change, streak, points, today: today_, rank } = useJourney(), [progress] = useStored('progress'), [settings] = useStored('settings'), [challenges] = useStored('challenges'), [labs] = useStored('labs'), way = useWay(), { called, hi } = useName();
  const [queue, setQueue] = useState([]), today = dayName(new Date()), learnedToday = !!journey.days[today];
  const say = (m) => setQueue((q) => [...q, { ...m, text: called ? `${hi('Well done.')} ${m.text}` : m.text }]);

  useEffect(() => {
    const fresh = deserved(journey, progress, way.lessons.map((l) => ({ key: way.key(l.key), level: l.level, hard: hasChallenge(way, l.key) })), { challenges, need: settings.stars, labs: { best: labs.best, ids: way.easy ? [] : way.lessons.flatMap((l) => labsOf(l.key).map((lab) => lab.id)), hard: way.lessons.flatMap((l) => labsOf(l.key).filter((lab) => lab.hard).map((lab) => lab.id)) } }).filter((id) => !journey.earned[id]);
    if (fresh.length === 0) return;
    change((j) => ({ ...j, earned: { ...j.earned, ...Object.fromEntries(fresh.map((id) => [id, today])) } }));
    if (fresh.length > 2) say({ medal: fresh[fresh.length - 1], title: `${fresh.length} new badges`, text: 'They are all under your progress.' });
    else fresh.forEach((id) => { const b = BADGES.find((x) => x.id === id); say({ medal: id, title: `New badge: ${b.name}`, text: b.how }); });
  }, [journey, progress, way, challenges, labs, settings.stars]);
  // Certificates: the day is noted once, and stays.
  useEffect(() => {
    const got = standing(certifiable(way)[0], progress, certifiable(way)[1]).filter((x) => x.reached && !journey.certified[certificateKey(x.id, way)]);
    if (got.length === 0) return;
    change((j) => ({ ...j, certified: { ...j.certified, ...Object.fromEntries(got.map((x) => [certificateKey(x.id, way), today])) } }));
    const best = got[got.length - 1];
    say({ tune: 'perfect', medal: best.medal, title: `${best.name} certificate`, text: 'It is under your progress, with your name on it.' });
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

  // A celebration is a screen of its own. It waits until a quiz or a reading is over, stays until the
  // learner goes on, and then the next one comes, if there are more.
  const calm = useCalm(), now = calm ? queue[0] : undefined;
  useEffect(() => {
    if (!now) return;
    sound(now.tune || 'reward');
    AccessibilityInfo.announceForAccessibility(`${now.title}. ${now.text}`);
  }, [now]);
  if (!now) return null;
  const more = queue.length - 1, next = () => setQueue((q) => q.slice(1));
  return (
    <View accessibilityViewIsModal aria-modal style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, alignItems: 'center', justifyContent: 'center', padding: 20, paddingTop: top + 20, backgroundColor: c.page }}>
      <View accessible accessibilityRole="header" accessibilityLabel={`${now.title}. ${now.text}`} style={{ width: Math.min(width - 40, 460), alignItems: 'center', gap: 6 }}>
        <View style={{ flexDirection: 'row', alignItems: 'flex-end', justifyContent: 'center', gap: 8 }}>
          <Mascot key={`pico ${now.title}`} pose="cap" size={150} />
          {now.medal ? <Medal id={now.medal} size={130} /> : now.prop ? <Prop key={`prop ${now.title}`} name={now.prop} size={130} /> : <Beat><Icon name="streak" size={130} /></Beat>}
        </View>
        <Text style={{ color: c.ink, fontSize: 28, lineHeight: 34, fontWeight: '800', textAlign: 'center', marginTop: 10 }}>{now.title}</Text>
        <Text style={{ color: c.soft, fontSize: 17, lineHeight: 24, textAlign: 'center' }}>{now.text}</Text>
        {more > 0 && <Text style={{ color: c.accent, fontSize: 14, fontWeight: '700', marginTop: 4 }}>{more === 1 ? 'One more after this.' : `${more} more after this.`}</Text>}
      </View>
      <View style={{ width: Math.min(width - 40, 460), gap: 10, marginTop: 26 }}>
        <Button c={c} main title="Continue" onPress={next} />
        <Button c={c} title="See my progress" onPress={() => { setQueue([]); onPress(); }} />
      </View>
    </View>
  );
}
