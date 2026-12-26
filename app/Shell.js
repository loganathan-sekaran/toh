// The frame every lesson sits in. The home screen is in Home.js.
//
// A lesson fills the screen and does not scroll as a page: the picture, the status and the
// controls stay put, and one panel at a time is shown below them, chosen with the tabs at
// the bottom. A panel scrolls inside itself only if its content is longer than the space.
import { useContext, useEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { Icon, OnScreen } from './Mascot';
import { Rise } from './Motion';
import { sound } from './sounds';
import { useWay } from './useWay';

// The younger classes get three tabs.
const EASY_TABS = { ideas: 'Story', watch: 'Watch', quiz: 'Quiz' };

// Keeps a panel alive while it is hidden, so that what you did in it is still there when
// you come back, without redrawing it while it cannot be seen.
function Keep({ visible, fill, render }) {
  const drawn = useRef(null), seen = useContext(OnScreen) && visible;
  if (visible) drawn.current = render();
  if (fill) return <OnScreen.Provider value={seen}><View style={{ flex: 1, display: visible ? 'flex' : 'none' }}><Rise when={visible} from={12} style={{ flex: 1 }}>{drawn.current}</Rise></View></OnScreen.Provider>;
  return (
    <OnScreen.Provider value={seen}><ScrollView style={{ flex: 1, display: visible ? 'flex' : 'none' }} contentContainerStyle={{ paddingBottom: 16 }}><Rise when={visible} from={12}>{drawn.current}</Rise></ScrollView></OnScreen.Provider>
  );
}

// A tab can be `quiet` (hides the status and controls, for the introduction) and `fill`
// (lays out its own space and does its own scrolling). `alone` leaves out the picture too.
export function LessonShell({ c, width, height, bottom, title, onBack, stage, status, transport, tabs: all, tab, setTab }) {
  const way = useWay(), tabs = way.easy ? all.filter((t) => EASY_TABS[t.key] || t.easy).map((t) => ({ ...t, label: EASY_TABS[t.key] || t.label })) : all;
  const current = tabs.find((t) => t.key === tab) || tabs[0];
  const [visited, setVisited] = useState([current.key]);
  useEffect(() => { setVisited((list) => (list.includes(current.key) ? list : [...list, current.key])); }, [current.key]);
  // On a very short window nothing fits, so the lesson scrolls as a whole there. On a short
  // one the introduction is given the stage's room.
  const cramped = height < 560, showStage = !current.alone && !(current.quiet && height < 780);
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
          <Pressable key={t.key} onPress={() => { if (!on) sound('tab'); setTab(t.key); }} role="tab" aria-selected={on}
            style={{ flex: 1, height: 58, alignItems: 'center', justifyContent: 'center', gap: 2, borderTopWidth: 3, borderColor: on ? c.accent : 'transparent' }}>
            <Icon name={t.key} size={24} style={{ opacity: on ? 1 : 0.6 }} />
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
