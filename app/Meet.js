// Meet the model: before a model is trained, each of its parts is explained on its own picture, one page after the other.
// The pages and the picture of every lesson are in meet/index.js. Shell.js shows them in front of the training.
import { useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { MEET } from './meet';
import { useKept } from './useKept';
import { useWay } from './useWay';

// Whether the model of a lesson is still to be explained. It is once, for those who do not have the simple view.
export function useMeeting(lesson) {
  const [met, setMet] = useKept('met', {}), way = useWay(), has = !way.easy && !!MEET[lesson];
  return { has, due: has && !met[lesson], done: () => { if (has && !met[lesson]) setMet((all) => ({ ...all, [lesson]: true })); } };
}

// What is on the button that goes on. A long name takes the whole button, and one that would be cut is left out.
export const onward = (name) => (name.length <= 11 ? `Next: ${name} ›` : name.length <= 15 ? `${name} ›` : 'Next ›');

function Go({ title, main, onPress, label, c }) {
  return (
    <Pressable onPress={onPress} accessibilityRole="button" accessibilityLabel={label || title} style={({ pressed }) => ({ flex: main ? 1.6 : 1, minHeight: 50, borderRadius: 16, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 8, backgroundColor: main ? c.accent : c.panel, opacity: pressed ? 0.75 : 1 })}>
      <Text numberOfLines={1} style={{ color: main ? c.onAccent : c.ink, fontSize: 16, fontWeight: '800' }}>{title}</Text>
    </Pressable>
  );
}

// `room` is { wide, high }: the space for the whole screen of it. `side` puts the picture next to the words.
// The buttons stay in view, whatever the length of the words.
export function Meet({ lesson, room, side, c, onDone, first = 0, finish = 'Start the training', skip = 'Skip to the training' }) {
  const { pages, About } = MEET[lesson], [at, setAt] = useState(first), page = pages[at], last = at === pages.length - 1, next = pages[at + 1];
  const wide = side ? Math.floor((room.wide - 48) / 2) : room.wide - 32, high = Math.round(Math.max(150, Math.min(210, room.high * (side ? 0.6 : 0.26))));
  const picture = <About page={page} at={at} wide={wide} high={high} c={c} />;
  const words = (
    <View accessibilityLiveRegion="polite" style={{ marginTop: side ? 0 : 12 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 27, fontWeight: '800' }}>{page.name}</Text>
      <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 4 }}>{page.say}</Text>
    </View>
  );
  const scroll = (inside) => <ScrollView key={at} style={{ flex: 1 }} contentContainerStyle={{ paddingTop: 8, paddingBottom: 8 }}>{inside}</ScrollView>;
  return (
    <View style={{ flex: 1, width: room.wide, alignSelf: 'center', paddingHorizontal: 16 }}>
      {side ? <View style={{ flex: 1, flexDirection: 'row', gap: 16 }}><View style={{ width: wide }}>{scroll(picture)}</View>{scroll(words)}</View> : scroll(<>{picture}{words}</>)}
      <View style={{ flexDirection: 'row', justifyContent: 'center', gap: 2 }}>
        {pages.map((p, i) => (
          <Pressable key={p.name} onPress={() => setAt(i)} accessibilityRole="button" accessibilityLabel={`Page ${i + 1} of ${pages.length}: ${p.name}`} accessibilityState={{ selected: i === at }} style={{ flex: 1, maxWidth: 36, height: side ? 28 : 36, alignItems: 'center', justifyContent: 'center' }}>
            <View style={{ width: i === at ? 18 : 9, height: 9, borderRadius: 5, backgroundColor: i <= at ? c.accent : c.line }} />
          </Pressable>
        ))}
      </View>
      <View style={{ flexDirection: 'row', gap: 10, paddingBottom: 8 }}>
        {side && !last && <Go c={c} title={skip} onPress={onDone} />}
        {at > 0 && <Go c={c} title="‹ Back" label="Back to the page before" onPress={() => setAt(at - 1)} />}
        <Go c={c} main title={last ? finish : onward(next.name)} label={last ? finish : `Next: ${next.name}`} onPress={() => (last ? onDone() : setAt(at + 1))} />
      </View>
      {!side && <View style={{ height: 40 }}>{!last && <Pressable onPress={onDone} accessibilityRole="button" style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}><Text style={{ color: c.soft, fontSize: 15, fontWeight: '700' }}>{skip}</Text></Pressable>}</View>}
    </View>
  );
}
