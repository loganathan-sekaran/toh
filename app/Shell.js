// The frame every lesson sits in, and the home screen that lists the lessons.
//
// A lesson fills the screen and does not scroll as a page: the picture, the status and the
// controls stay put, and one panel at a time is shown below them, chosen with the tabs at
// the bottom. A panel scrolls inside itself only if its content is longer than the space.
import { useEffect, useRef, useState } from 'react';
import { Image, Pressable, ScrollView, Text, View } from 'react-native';
import { Mascot } from './Mascot';

// Keeps a panel alive while it is hidden, so that what you did in it is still there when
// you come back, without redrawing it while it cannot be seen.
function Keep({ visible, fill, render }) {
  const drawn = useRef(null);
  if (visible) drawn.current = render();
  if (fill) return <View style={{ flex: 1, display: visible ? 'flex' : 'none' }}>{drawn.current}</View>;
  return (
    <ScrollView style={{ flex: 1, display: visible ? 'flex' : 'none' }} contentContainerStyle={{ paddingBottom: 16 }}>{drawn.current}</ScrollView>
  );
}

// A tab can be `quiet` (hides the status and controls, for the introduction) and `fill`
// (lays out its own space and does its own scrolling).
export function LessonShell({ c, width, height, bottom, title, onBack, stage, status, transport, tabs, tab, setTab }) {
  const current = tabs.find((t) => t.key === tab) || tabs[0];
  const [visited, setVisited] = useState([current.key]);
  useEffect(() => { setVisited((list) => (list.includes(current.key) ? list : [...list, current.key])); }, [current.key]);
  // On a very short window nothing fits, so the lesson scrolls as a whole there. On a short
  // one the introduction is given the stage's room.
  const cramped = height < 560, showStage = !(current.quiet && height < 780);
  const fixed = (
    <>
      {showStage && stage}
      {!current.quiet && status}
      {!current.quiet && transport}
    </>
  );
  const bar = (
    <View accessibilityRole="tablist" style={{ flexDirection: 'row', borderTopWidth: 1, borderColor: c.line, paddingBottom: bottom, backgroundColor: c.page }}>
      {tabs.map((t) => {
        const on = t.key === current.key;
        return (
          <Pressable key={t.key} onPress={() => setTab(t.key)} role="tab" aria-selected={on}
            style={{ flex: 1, height: 52, alignItems: 'center', justifyContent: 'center', borderTopWidth: 3, borderColor: on ? c.accent : 'transparent' }}>
            <Text numberOfLines={1} style={{ color: on ? c.accent : c.soft, fontSize: tabs.length > 5 ? 13 : 14, fontWeight: on ? '800' : '600' }}>{t.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
  const top = (
    <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
      <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons"
        style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
        <Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text>
      </Pressable>
      <Text accessibilityRole="header" numberOfLines={1} style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>{title}</Text>
    </View>
  );
  if (cramped) {
    return (
      <View style={{ flex: 1, width, alignSelf: 'center' }}>
        {top}
        <ScrollView style={{ flex: 1 }}>
          {fixed}
          <View style={{ minHeight: current.fill ? 380 : 0, borderTopWidth: 1, borderColor: c.line, marginTop: 8 }}>{current.render()}</View>
        </ScrollView>
        {bar}
      </View>
    );
  }
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      {top}
      {fixed}
      <View style={{ flex: 1, borderTopWidth: 1, borderColor: c.line, marginTop: stage ? 8 : 0 }}>
        {tabs.filter((t) => visited.includes(t.key) || t.key === current.key).map((t) => (
          <Keep key={t.key} visible={t.key === current.key} fill={t.fill} render={t.render} />
        ))}
      </View>
      {bar}
    </View>
  );
}

// Pictures for the lesson cards, rendered in Blender by scripts/make_pictures.py.
const RENDERS = {
  basics: require('./assets/lessons/basics.png'),
  hanoi: require('./assets/lessons/hanoi.png'),
  river: require('./assets/lessons/river.png'),
  digits: require('./assets/lessons/digits.png'),
};

// Small drawings made of plain shapes, for a lesson that has no rendered picture yet.
const PICTURES = {
  networks: () => ( // three small networks of different shapes
    <View style={{ flexDirection: 'row', alignItems: 'flex-end', gap: 6 }}>
      {[[3, '#f2c230'], [5, '#7fd6cf'], [2, '#ef8a2b']].map(([n, color]) => (
        <View key={color} style={{ gap: 4 }}>{Array.from({ length: n }, (_, i) => <View key={i} style={{ width: 12, height: 12, borderRadius: 6, backgroundColor: color }} />)}</View>
      ))}
    </View>
  ),
  basics: () => ( // three dots joined to one: examples in, an answer out
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
      <View style={{ gap: 5 }}>{['#f2c230', '#ef8a2b', '#8fd08a'].map((color) => <View key={color} style={{ width: 14, height: 14, borderRadius: 7, backgroundColor: color }} />)}</View>
      <View style={{ width: 18, height: 3, backgroundColor: '#ffffff' }} />
      <View style={{ width: 24, height: 24, borderRadius: 12, backgroundColor: '#ffffff' }} />
    </View>
  ),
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
  { key: 'basics', name: 'Start here: the basics', kind: 'No experience needed', about: 'What AI is and how a machine learns, in nine short steps with a quiz.' },
  { key: 'networks', name: 'Which network when?', kind: 'A guide', about: 'The kinds of network, what data each suits, and how to choose between them.' },
  { key: 'hanoi', name: 'Tower of Hanoi', kind: 'Reinforcement learning', about: 'A network finds the rule on small towers and uses it on big ones.' },
  { key: 'river', name: 'River crossing', kind: 'Reinforcement learning', about: 'The farmer, wolf, goat and cabbage. A puzzle where memorising is enough.' },
  { key: 'digits', name: 'Handwritten digits', kind: 'Supervised learning', about: 'A convolutional network learns to read digits. See its filters form.' },
];
const COMING = ['Decision boundaries', 'Next letter (recurrent network)', 'Squeeze and rebuild (autoencoder)', 'Where to look (attention)', 'Maze',
  'Word meanings as positions', 'Happy or sad?', 'Forger and detective (GAN)'];

export function Home({ c, width, bottom, open, started, openSettings }) {
  return (
    <ScrollView contentContainerStyle={{ width, alignSelf: 'center', paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: 20 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
          <Mascot pose="graduate" size={56} />
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 34, lineHeight: 38, fontWeight: '800' }}>AI Tutor</Text>
        </View>
        <Pressable onPress={openSettings} accessibilityRole="button" style={{ minHeight: 44, paddingHorizontal: 16, borderRadius: 22, justifyContent: 'center', backgroundColor: c.panel }}>
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Settings</Text>
        </Pressable>
      </View>
      <Text style={{ color: c.soft, fontSize: 16, lineHeight: 23, marginTop: 6 }}>
        Learn how AI learns. Small models train on this device while you watch every step. Pick a lesson.
      </Text>
      {LESSONS.map((lesson) => {
        const Picture = PICTURES[lesson.key], render = RENDERS[lesson.key];
        return (
          <Pressable key={lesson.key} onPress={() => open(lesson.key)} accessibilityRole="button" accessibilityLabel={`${lesson.name}. ${lesson.kind}. ${lesson.about}`}
            style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 14, marginTop: 14, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, opacity: pressed ? 0.8 : 1 })}>
            <View style={{ width: 112, alignSelf: 'stretch', minHeight: 112, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
              {render ? <Image source={render} style={{ width: 100, height: 100 }} resizeMode="contain" accessibilityIgnoresInvertColors /> : <Picture />}
            </View>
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
