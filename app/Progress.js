// The progress screen: how far you are, your days in a row, your badges and your bookmarks.
import { askedOf, enough } from './core/stars';
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { Pager } from './Pager';
import { BADGES, RANKS, firstsOf, rowOf, bestDay, clock, lastDays, longest, passed, rows, share } from './core/journey';
import { CONCEPTS } from './concepts';
import { Icon, Mascot } from './Mascot';
import { Beat } from './Counters';
import { Medal } from './Medal';
import { Prop } from './Prop';
import { baseOf, gradeOf } from './classes';
import { useName } from './useName';
import { Certificates } from './Certificate';
import { useWay } from './useWay';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { Heading } from './ui';
import { Bar } from './Motion';

const LETTERS = ['S', 'M', 'T', 'W', 'T', 'F', 'S'];
export const lessonShare = (key, journey, progress) => share(key, CONCEPTS[key].length, journey, progress);
export const overall = (way, journey, progress) => way.lessons.reduce((s, l) => s + lessonShare(way.key(l.key), journey, progress), 0) / way.lessons.length;

// The last seven days as a row of circles, today at the end.
export function Week({ days, c, size = 34 }) {
  const { rested } = rows(days, new Date());
  return (
    <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
      {lastDays(days, new Date(), 7).map((d) => (
        <View key={d.name} style={{ alignItems: 'center', gap: 3 }} accessible accessibilityLabel={`${d.name}: ${d.done ? 'learned' : rested.has(d.name) ? 'a rest day' : d.today ? 'not yet' : 'no learning'}`}>
          <View style={{ width: size, height: size, borderRadius: size / 2, alignItems: 'center', justifyContent: 'center', backgroundColor: d.done ? '#ef8a2b' : rested.has(d.name) ? '#ef8a2b55' : c.panel, borderWidth: d.today ? 2.5 : 0, borderColor: c.ink }}>
            <Text style={{ color: d.done ? '#ffffff' : c.soft, fontSize: size * 0.42, fontWeight: '800' }}>{d.done ? '✓' : rested.has(d.name) ? 'z' : ''}</Text>
          </View>
          <Text style={{ color: d.today ? c.ink : c.soft, fontSize: 13, fontWeight: d.today ? '800' : '500' }}>{LETTERS[d.date.getDay()]}</Text>
        </View>
      ))}
    </View>
  );
}

// Points on each of the last seven days, with the daily goal as a line.
function PointDays({ points, goal, c }) {
  const days = lastDays({}, new Date(), 7), most = Math.max(goal * 1.25, ...days.map((d) => points[d.name] || 0));
  return (
    <View style={{ height: 118, marginTop: 14 }} accessible accessibilityLabel={`Points in the last seven days: ${days.map((d) => points[d.name] || 0).join(', ')}. The goal is ${goal}.`}>
      <View style={{ position: 'absolute', left: 0, right: 0, bottom: 22 + 76 * goal / most, borderTopWidth: 2, borderStyle: 'dashed', borderColor: c.soft, opacity: 0.6 }} />
      <View style={{ flexDirection: 'row', alignItems: 'flex-end', height: 118, gap: 10 }}>
        {days.map((d) => {
          const n = points[d.name] || 0;
          return (
            <View key={d.name} style={{ flex: 1, alignItems: 'center' }}>
              <Text style={{ color: c.ink, fontSize: 13, fontWeight: '800' }}>{n || ''}</Text>
              <View style={{ alignSelf: 'stretch', height: Math.max(3, 76 * n / most), borderRadius: 5, backgroundColor: n >= goal ? c.best : n ? c.bar : c.panel }} />
              <Text style={{ color: d.today ? c.ink : c.soft, fontSize: 13, lineHeight: 22, fontWeight: d.today ? '800' : '500' }}>{LETTERS[d.date.getDay()]}</Text>
            </View>
          );
        })}
      </View>
    </View>
  );
}

export function Bookmarks({ c, open, most = Infinity }) {
  const { journey, mark } = useJourney(), way = useWay();
  const shown = journey.marks.filter((m) => gradeOf(m.lesson) === way.grade && CONCEPTS[m.lesson] && CONCEPTS[m.lesson][m.idea]).slice(0, most);
  if (shown.length === 0) return <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 4 }}>Nothing here yet. Tap "Save" beside an idea you want to come back to.</Text>;
  return shown.map((m) => (
    <View key={`${m.lesson}-${m.idea}`} style={{ flexDirection: 'row', alignItems: 'center', borderRadius: 14, backgroundColor: c.panel, marginTop: 8 }}>
      <Pressable onPress={() => open(baseOf(m.lesson), m.idea)} accessibilityRole="button" style={{ flex: 1, paddingVertical: 10, paddingLeft: 14, minHeight: 52, justifyContent: 'center' }}>
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{CONCEPTS[m.lesson][m.idea].term}</Text>
        <Text style={{ color: c.soft, fontSize: 14 }}>{[...way.lessons, ...way.later].find((l) => l.key === baseOf(m.lesson)).name}</Text>
      </Pressable>
      <Pressable onPress={() => mark(m.lesson, m.idea)} accessibilityRole="button" accessibilityLabel={`Remove the bookmark ${CONCEPTS[m.lesson][m.idea].term}`} style={{ width: 52, height: 52, alignItems: 'center', justifyContent: 'center' }}><Icon name="bookmark" size={24} /></Pressable>
    </View>
  ));
}

// The parts of the progress screen, side by side (see Pager.js).
const PARTS = [['overview', 'Overview'], ['points', 'Points'], ['records', 'Records'], ['badges', 'Badges'], ['awards', 'Certificates'], ['levels', 'Layers'], ['saved', 'Bookmarks']];

export function Progress({ c, width, bottom, onBack, open, openSettings, openCertificate }) {
  const { called, hi } = useName();
  const { journey, streak, points, today: pointsToday, rank } = useJourney(), [progress] = useStored('progress'), [settings] = useStored('settings');
  const way = useWay(), all = overall(way, journey, progress), done = way.lessons.filter((l) => enough(progress[way.key(l.key)], askedOf(settings))).length, best = longest(journey.days), days = Object.keys(journey.days).length;
  const got = BADGES.filter((b) => journey.earned[b.id]).length, today = lastDays(journey.days, new Date(), 1)[0].done;
  const block = { paddingHorizontal: 16, marginTop: 14 }, [part, setPart] = useState('overview');
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text></Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Your progress</Text>
      </View>
      <Pager pages={PARTS} page={part} onPage={setPart} c={c} bottom={bottom} words={['The page before', 'The next page']}>
        {part === 'overview' && <>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 14, paddingHorizontal: 16, marginTop: 6 }}>
          <Mascot pose={all >= 0.999 ? 'cap' : all > 0 ? 'idea' : 'wave'} size={104} />
          <View style={{ flex: 1 }}>
            {!!called && <Text numberOfLines={1} style={{ color: c.ink, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{called}</Text>}
            <Text style={{ color: c.ink, fontSize: 40, lineHeight: 46, fontWeight: '800' }}>{Math.floor(all * 100)}%</Text>
            <Text style={{ color: c.soft, fontSize: 15, marginBottom: 6 }}>{done} of {way.lessons.length} lessons done</Text>
            <Bar value={all} c={c} height={14} />
          </View>
        </View>
        <View style={block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, marginBottom: 12 }}>
            <Beat on={streak > 0}><Icon name="streak" size={64} style={{ opacity: streak ? 1 : 0.35 }} /></Beat>
            <View style={{ flex: 1 }}>
              <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>{streak === 0 ? 'No streak yet' : `${streak} ${streak === 1 ? 'day' : 'days'} in a row`}</Text>
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{today ? 'Today counts already. Well done.' : streak ? 'Finish an idea walk, a quiz or a training today to keep it.' : 'Finish an idea walk, a quiz or a training to start one.'}</Text>
            </View>
          </View>
          <Week days={journey.days} c={c} size={38} />
          <Text style={{ color: c.soft, fontSize: 15, marginTop: 10 }}>Longest: {best} {best === 1 ? 'day' : 'days'}. Days with learning: {days}. One missed day in seven is a rest day and does not end your streak.</Text>
          <Pressable onPress={openSettings} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 10, minHeight: 52, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, marginTop: 12 }}>
            <Prop name="bell" size={34} />
            <Text style={{ flex: 1, color: c.ink, fontSize: 16, fontWeight: '700' }}>{settings.remind ? `Daily reminder at ${clock(settings.remindAt)}` : 'Set a daily reminder'}</Text>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </>}
        {part === 'points' && <>
        <View style={block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}><Prop name="rocket" size={64} rounds={4} /><Heading c={c}>Points</Heading></View>
          <View style={{ flexDirection: 'row', alignItems: 'baseline', justifyContent: 'space-between', marginTop: 4 }}>
            <Text style={{ color: c.ink, fontSize: 28, fontWeight: '800' }}>{points.toLocaleString()}</Text>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>Rank {rank.number} of {RANKS.length}: {rank.name}</Text>
          </View>
          <View style={{ marginTop: 4 }}><Bar value={rank.share} c={c} colour={c.bar} height={12} /></View>
          <Text style={{ color: c.soft, fontSize: 15, marginTop: 4 }}>{rank.next ? `${rank.missing} more to become ${rank.next === 'Explorer' || rank.next === 'Expert' ? 'an' : 'a'} ${rank.next}.` : 'The highest rank there is.'}</Text>
          <PointDays points={journey.points} goal={settings.goal} c={c} />
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>Points stand for effort: 5 for a new idea, 10 for a right answer, 20 more for a perfect round, 15 for a training, 30 for a working model in the Lab. Each question pays once a day, and in full again on another day.</Text>
        </View>
        </>}
        {part === 'records' && <>
        <View style={block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}><Prop name="trophy" size={64} rounds={4} /><Heading c={c}>Your records</Heading></View>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 8 }}>
            {[['Best day', bestDay(journey.points), 'points'], ['Today', pointsToday, 'points'], ['Perfect first tries', firstsOf(journey), 'quizzes and labs'], ['First tries in a row', rowOf(journey).now, `perfect now, ${rowOf(journey).best} at best`], ['Longest streak', best, best === 1 ? 'day' : 'days'], ['Perfect quizzes', way.lessons.filter((l) => { const b = progress[way.key(l.key)]; return b && b.right === b.of; }).length, `of ${way.lessons.length} lessons`]].map(([name, n, unit]) => (
              <View key={name} style={{ flexGrow: 1, flexBasis: '45%', borderRadius: 14, backgroundColor: c.panel, padding: 12 }}>
                <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>{name}</Text>
                <Text style={{ color: c.ink, fontSize: 24, lineHeight: 29, fontWeight: '800' }}>{n}</Text>
                <Text style={{ color: c.soft, fontSize: 13 }}>{unit}</Text>
              </View>
            ))}
          </View>
        </View>
        </>}
        {part === 'badges' && <>
        <View style={block}>
          <Heading c={c}>Badges</Heading>
          <Text style={{ color: c.soft, fontSize: 15 }}>{got} of {BADGES.length} earned.</Text>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginTop: 8 }}>
            {BADGES.map((b) => {
              const has = !!journey.earned[b.id];
              return (
                <View key={b.id} accessible accessibilityLabel={`${b.name}. ${has ? 'Earned.' : `Not earned yet. ${b.how}`}`} style={{ width: '33.33%', alignItems: 'center', paddingHorizontal: 4, marginBottom: 16 }}>
                  <Medal id={b.id} size={80} earned={has} />
                  <Text style={{ color: has ? c.ink : c.soft, fontSize: 14, lineHeight: 18, fontWeight: '800', textAlign: 'center', marginTop: 2 }}>{b.name}</Text>
                  <Text style={{ color: c.soft, fontSize: 13, lineHeight: 17, textAlign: 'center' }}>{has ? 'Earned' : b.how}</Text>
                </View>
              );
            })}
          </View>
        </View>
        </>}
        {part === 'awards' && <>
        <View style={[block, { marginTop: 12 }]}><Certificates c={c} show={openCertificate} /></View>
        </>}
        {part === 'levels' && <>
        <View style={block}>
          <Heading c={c}>Layers</Heading>
          {way.levels.map((level, i) => {
            const lessons = way.lessons.filter((l) => l.level === i), v = lessons.reduce((s, l) => s + lessonShare(way.key(l.key), journey, progress), 0) / lessons.length;
            if (lessons.length === 0) return null;
            return (
              <View key={level.name} style={{ marginTop: 10 }}>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', gap: 8 }}><Text style={{ flex: 1, color: c.ink, fontSize: 15, fontWeight: '700' }}>{level.name}</Text><Text style={{ color: c.soft, fontSize: 15 }}>{lessons.filter((l) => passed(progress[way.key(l.key)])).length} of {lessons.length}</Text></View>
                <View style={{ marginTop: 4 }}><Bar value={v} c={c} /></View>
              </View>
            );
          })}
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>Hearing all ideas of a lesson is one half of it. Passing its quiz, with at most one mistake, is the other.</Text>
        </View>
        </>}
        {part === 'saved' && <>
        <View style={block}>
          <Heading c={c}>Bookmarks</Heading>
          <Bookmarks c={c} open={open} />
        </View>
        </>}
      </Pager>
    </View>
  );
}
