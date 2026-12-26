// The progress screen: how far you are, your days in a row, your badges and your bookmarks.
import { Pressable, ScrollView, Text, View } from 'react-native';
import { BADGES, clock, lastDays, longest, passed, share } from './core/journey';
import { CONCEPTS } from './concepts';
import { Icon, Mascot } from './Mascot';
import { Medal } from './Medal';
import { LESSONS, LEVELS } from './path';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { Heading } from './ui';

const LETTERS = ['S', 'M', 'T', 'W', 'T', 'F', 'S'];
export const lessonShare = (key, journey, progress) => share(key, CONCEPTS[key].length, journey, progress);
export const overall = (journey, progress) => LESSONS.reduce((s, l) => s + lessonShare(l.key, journey, progress), 0) / LESSONS.length;

export function Bar({ value, c, colour, height = 10, back }) {
  return <View style={{ height, borderRadius: height / 2, backgroundColor: back || c.panel, overflow: 'hidden' }}><View style={{ height, borderRadius: height / 2, backgroundColor: colour || c.best, width: `${value > 0 ? Math.max(2, value * 100) : 0}%` }} /></View>;
}

// The last seven days as a row of circles, today at the end.
export function Week({ days, c, size = 34 }) {
  return (
    <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
      {lastDays(days, new Date(), 7).map((d) => (
        <View key={d.name} style={{ alignItems: 'center', gap: 3 }} accessible accessibilityLabel={`${d.name}: ${d.done ? 'learned' : d.today ? 'not yet' : 'no learning'}`}>
          <View style={{ width: size, height: size, borderRadius: size / 2, alignItems: 'center', justifyContent: 'center', backgroundColor: d.done ? '#ef8a2b' : c.panel, borderWidth: d.today ? 2.5 : 0, borderColor: c.ink }}>
            <Text style={{ color: d.done ? '#ffffff' : c.soft, fontSize: size * 0.42, fontWeight: '800' }}>{d.done ? '✓' : ''}</Text>
          </View>
          <Text style={{ color: d.today ? c.ink : c.soft, fontSize: 13, fontWeight: d.today ? '800' : '500' }}>{LETTERS[d.date.getDay()]}</Text>
        </View>
      ))}
    </View>
  );
}

export function Bookmarks({ c, open, most = Infinity }) {
  const { journey, mark } = useJourney();
  const shown = journey.marks.filter((m) => CONCEPTS[m.lesson] && CONCEPTS[m.lesson][m.idea]).slice(0, most);
  if (shown.length === 0) return <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 4 }}>Nothing here yet. Tap "Bookmark" beside an idea you want to come back to.</Text>;
  return shown.map((m) => (
    <View key={`${m.lesson}-${m.idea}`} style={{ flexDirection: 'row', alignItems: 'center', borderRadius: 14, backgroundColor: c.panel, marginTop: 8 }}>
      <Pressable onPress={() => open(m.lesson, m.idea)} accessibilityRole="button" style={{ flex: 1, paddingVertical: 10, paddingLeft: 14, minHeight: 52, justifyContent: 'center' }}>
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{CONCEPTS[m.lesson][m.idea].term}</Text>
        <Text style={{ color: c.soft, fontSize: 14 }}>{LESSONS.find((l) => l.key === m.lesson).name}</Text>
      </Pressable>
      <Pressable onPress={() => mark(m.lesson, m.idea)} accessibilityRole="button" accessibilityLabel={`Remove the bookmark ${CONCEPTS[m.lesson][m.idea].term}`} style={{ width: 52, height: 52, alignItems: 'center', justifyContent: 'center' }}><Icon name="bookmark" size={24} /></Pressable>
    </View>
  ));
}

export function Progress({ c, width, bottom, onBack, open, openSettings }) {
  const { journey, streak } = useJourney(), [progress] = useStored('progress'), [settings] = useStored('settings');
  const all = overall(journey, progress), done = LESSONS.filter((l) => passed(progress[l.key])).length, best = longest(journey.days), days = Object.keys(journey.days).length;
  const got = BADGES.filter((b) => journey.earned[b.id]).length, today = lastDays(journey.days, new Date(), 1)[0].done;
  const block = { paddingHorizontal: 16, marginTop: 28 };
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text></Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Your progress</Text>
      </View>
      <ScrollView contentContainerStyle={{ paddingBottom: bottom + 28 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 14, paddingHorizontal: 16, marginTop: 6 }}>
          <Mascot pose={all >= 0.999 ? 'cap' : all > 0 ? 'idea' : 'wave'} size={104} />
          <View style={{ flex: 1 }}>
            <Text style={{ color: c.ink, fontSize: 40, lineHeight: 46, fontWeight: '800' }}>{Math.floor(all * 100)}%</Text>
            <Text style={{ color: c.soft, fontSize: 15, marginBottom: 6 }}>{done} of {LESSONS.length} lessons done</Text>
            <Bar value={all} c={c} height={14} />
          </View>
        </View>

        <View style={block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, marginBottom: 12 }}>
            <Icon name="streak" size={52} style={{ opacity: streak ? 1 : 0.35 }} />
            <View style={{ flex: 1 }}>
              <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>{streak === 0 ? 'No streak yet' : `${streak} ${streak === 1 ? 'day' : 'days'} in a row`}</Text>
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{today ? 'Today counts already. Well done.' : streak ? 'Finish an idea walk, a quiz or a training today to keep it.' : 'Finish an idea walk, a quiz or a training to start one.'}</Text>
            </View>
          </View>
          <Week days={journey.days} c={c} size={38} />
          <Text style={{ color: c.soft, fontSize: 15, marginTop: 10 }}>Longest: {best} {best === 1 ? 'day' : 'days'}. Days with learning: {days}.</Text>
          <Pressable onPress={openSettings} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 10, minHeight: 52, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, marginTop: 12 }}>
            <Icon name="reminder" size={26} />
            <Text style={{ flex: 1, color: c.ink, fontSize: 16, fontWeight: '700' }}>{settings.remind ? `Daily reminder at ${clock(settings.remindAt)}` : 'Set a daily reminder'}</Text>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>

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

        <View style={[block, { marginTop: 12 }]}>
          <Heading c={c}>Levels</Heading>
          {LEVELS.map((level, i) => {
            const lessons = LESSONS.filter((l) => l.level === i), v = lessons.reduce((s, l) => s + lessonShare(l.key, journey, progress), 0) / lessons.length;
            return (
              <View key={level.name} style={{ marginTop: 10 }}>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', gap: 8 }}><Text style={{ flex: 1, color: c.ink, fontSize: 15, fontWeight: '700' }}>{level.name}</Text><Text style={{ color: c.soft, fontSize: 15 }}>{lessons.filter((l) => passed(progress[l.key])).length} of {lessons.length}</Text></View>
                <View style={{ marginTop: 4 }}><Bar value={v} c={c} /></View>
              </View>
            );
          })}
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>Hearing all ideas of a lesson is one half of it. Getting 5 of 6 right in its quiz is the other.</Text>
        </View>

        <View style={block}>
          <Heading c={c}>Bookmarks</Heading>
          <Bookmarks c={c} open={open} />
        </View>
      </ScrollView>
    </View>
  );
}
