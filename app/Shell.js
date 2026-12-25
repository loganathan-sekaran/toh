// The frame every lesson sits in, and the home screen that lists the lessons.
//
// A lesson fills the screen and does not scroll as a page: the picture, the status and the
// controls stay put, and one panel at a time is shown below them, chosen with the tabs at
// the bottom. A panel scrolls inside itself only if its content is longer than the space.
import { useEffect, useRef } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';

export function LessonShell({ c, width, bottom, title, onBack, stage, status, transport, tabs, tab, setTab }) {
  // The introduction needs the room, and nothing is running yet, so it hides the controls.
  const panel = useRef(null), current = tabs.find((t) => t.key === tab) || tabs[0];
  useEffect(() => { if (panel.current) panel.current.scrollTo({ y: 0, animated: false }); }, [tab]);
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons"
          style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
          <Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text>
        </Pressable>
        <Text accessibilityRole="header" numberOfLines={1} style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>{title}</Text>
      </View>
      {stage}
      {!current.quiet && status}
      {!current.quiet && transport}
      <ScrollView ref={panel} style={{ flex: 1, borderTopWidth: 1, borderColor: c.line, marginTop: 8 }} contentContainerStyle={{ paddingBottom: 16 }}>
        {current.render()}
      </ScrollView>
      <View accessibilityRole="tablist" style={{ flexDirection: 'row', borderTopWidth: 1, borderColor: c.line, paddingBottom: bottom, backgroundColor: c.page }}>
        {tabs.map((t) => {
          const on = t.key === current.key;
          return (
            <Pressable key={t.key} onPress={() => setTab(t.key)} role="tab" aria-selected={on}
              style={{ flex: 1, height: 52, alignItems: 'center', justifyContent: 'center', borderTopWidth: 3, borderColor: on ? c.accent : 'transparent' }}>
              <Text numberOfLines={1} style={{ color: on ? c.accent : c.soft, fontSize: 14, fontWeight: on ? '800' : '600' }}>{t.label}</Text>
            </Pressable>
          );
        })}
      </View>
    </View>
  );
}

// Small drawings for the lesson cards, made of plain shapes.
const PICTURES = {
  hanoi: () => (
    <View style={{ alignItems: 'center', justifyContent: 'flex-end', height: 56 }}>
      {[['#f2c230', 18], ['#ef8a2b', 30], ['#e2513b', 42], ['#d13f7c', 54]].map(([color, w]) => (
        <View key={w} style={{ width: w, height: 10, borderRadius: 5, backgroundColor: color, marginTop: 2 }} />
      ))}
    </View>
  ),
  river: () => (
    <View style={{ flexDirection: 'row', height: 56, width: 64, borderRadius: 8, overflow: 'hidden' }}>
      <View style={{ flex: 1, justifyContent: 'center', alignItems: 'center', gap: 4 }}>
        <View style={{ width: 16, height: 10, borderRadius: 5, backgroundColor: '#b9a3e0' }} />
        <View style={{ width: 16, height: 10, borderRadius: 5, backgroundColor: '#8fd08a' }} />
      </View>
      <View style={{ width: 18, backgroundColor: '#2f8fbd' }} />
      <View style={{ flex: 1, justifyContent: 'center', alignItems: 'center', gap: 4 }}>
        <View style={{ width: 16, height: 10, borderRadius: 5, backgroundColor: '#f2c230' }} />
        <View style={{ width: 16, height: 10, borderRadius: 5, backgroundColor: '#f4d9b8' }} />
      </View>
    </View>
  ),
  digits: () => { // a 7 on a 5x6 grid
    const ink = ['11111', '00011', '00110', '00100', '01100', '01000'];
    return (
      <View style={{ backgroundColor: '#ffffff', borderRadius: 6, padding: 4 }}>
        {ink.map((row, i) => (
          <View key={i} style={{ flexDirection: 'row' }}>
            {[...row].map((v, j) => <View key={j} style={{ width: 9, height: 8, backgroundColor: v === '1' ? '#12282c' : '#ffffff' }} />)}
          </View>
        ))}
      </View>
    );
  },
};

export const LESSONS = [
  { key: 'hanoi', name: 'Tower of Hanoi', kind: 'Reinforcement learning', about: 'A network finds the rule on small towers and uses it on big ones.' },
  { key: 'river', name: 'River crossing', kind: 'Reinforcement learning', about: 'The farmer, wolf, goat and cabbage. A puzzle where memorising is enough.' },
  { key: 'digits', name: 'Handwritten digits', kind: 'Supervised learning', about: 'A convolutional network learns to read digits. See its filters form.' },
];
const COMING = ['Decision boundaries', 'Next letter (recurrent network)', 'Squeeze and rebuild (autoencoder)', 'Where to look (attention)', 'Maze',
  'Word meanings as positions', 'Happy or sad?', 'Forger and detective (GAN)'];

export function Home({ c, width, bottom, open, started }) {
  return (
    <ScrollView contentContainerStyle={{ width, alignSelf: 'center', paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 34, lineHeight: 38, fontWeight: '800', marginTop: 20 }}>Watch it learn</Text>
      <Text style={{ color: c.soft, fontSize: 16, lineHeight: 23, marginTop: 6 }}>
        Small models learn on this device while you watch every step. Pick a lesson.
      </Text>
      {LESSONS.map((lesson) => {
        const Picture = PICTURES[lesson.key];
        return (
          <Pressable key={lesson.key} onPress={() => open(lesson.key)} accessibilityRole="button" accessibilityLabel={`${lesson.name}. ${lesson.kind}. ${lesson.about}`}
            style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 14, marginTop: 14, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, opacity: pressed ? 0.8 : 1 })}>
            <View style={{ width: 96, alignSelf: 'stretch', minHeight: 104, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}><Picture /></View>
            <View style={{ flex: 1, paddingVertical: 12, paddingRight: 12 }}>
              <Text style={{ color: c.soft, fontSize: 13, fontWeight: '700' }}>{lesson.kind}{started.includes(lesson.key) ? '  ·  in progress' : ''}</Text>
              <Text style={{ color: c.ink, fontSize: 20, lineHeight: 25, fontWeight: '800' }}>{lesson.name}</Text>
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20, marginTop: 2 }}>{lesson.about}</Text>
            </View>
          </Pressable>
        );
      })}
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800', marginTop: 24 }}>Planned next</Text>
      <Text style={{ color: c.soft, fontSize: 15, lineHeight: 22, marginTop: 4 }}>{COMING.join(' · ')}</Text>
    </ScrollView>
  );
}
