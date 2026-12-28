// The frame every lesson sits in. The home screen is in Home.js.
//
// A lesson fills the screen and does not scroll as a page: the picture, the status and the
// controls stay put, and one panel at a time is shown below them, chosen with the tabs at
// the bottom. A panel scrolls inside itself only if its content is longer than the space.
import { createContext, useContext, useEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Icon, OnScreen } from './Mascot';
import { Counters } from './Counters';
import { useSpot } from './spots';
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

// Whether the lesson is shown wide. Then the ideas fill the whole screen, and what is around them
// otherwise comes from here: { rail, bottom, edge }, the tabs at the side and what the screen itself
// takes at its edges. Null when upright.
export const WideFrame = createContext(null);
// Opens a lesson by its key, from anywhere inside another one.
export const OpenLesson = createContext(null);
const RAIL = 78;
// The room of one column when the window is wide: `width` and `height` for a lesson, or null.
export const wideRoom = (width, height) => (width > height && height < 700 ? { width: Math.floor((width - RAIL) / 2), height: Math.round(height * 1.7) } : null);

// A tab can be `quiet` (hides the status and controls, for the introduction) and `fill`
// (lays out its own space and does its own scrolling). `alone` leaves out the picture too.
export function LessonShell({ c, width, height, bottom, room, title, onBack, stage, status, transport, tabs: all, tab, setTab }) {
  const way = useWay(), tabs = way.easy ? all.filter((t) => EASY_TABS[t.key] || t.easy).map((t) => ({ ...t, label: EASY_TABS[t.key] || t.label })) : all;
  const current = tabs.find((t) => t.key === tab) || tabs[0];
  const backSpot = useSpot('lesson-back'), tabsSpot = useSpot('lesson-tabs');
  const [visited, setVisited] = useState([current.key]);
  useEffect(() => { setVisited((list) => (list.includes(current.key) ? list : [...list, current.key])); }, [current.key]);
  // `room` is the real window when it is wide: the tabs go to the side, and the picture and the panel
  // stand next to each other. It is the same tree both ways, so nothing starts again when the phone is turned.
  const edge = useSafeAreaInsets(), wide = !!room, full = wide && current.key === 'ideas';
  const showStage = !current.alone && (wide ? !current.quiet : !(current.quiet && height < 780)), beside = !current.quiet || showStage;
  const fixed = (
    <>
      {showStage && stage}
      {!current.quiet && status}
      {!current.quiet && transport}
    </>
  );
  const bar = (
    <View ref={tabsSpot} collapsable={false} accessibilityRole="tablist" style={wide ? { flex: 1, justifyContent: 'space-evenly' } : { flexDirection: 'row', borderTopWidth: 1, borderColor: c.line, paddingBottom: bottom, backgroundColor: c.page }}>
      {tabs.map((t) => {
        const on = t.key === current.key;
        return (
          <Pressable key={t.key} onPress={() => { if (!on) sound('tab'); setTab(t.key); }} role="tab" aria-selected={on}
            style={{ alignItems: 'center', justifyContent: 'center', borderColor: on ? c.accent : 'transparent', ...(wide ? { minHeight: 44, flexShrink: 1, borderLeftWidth: 3 } : { flex: 1, height: 58, gap: 2, borderTopWidth: 3 }) }}>
            <Icon name={t.key} size={24} style={{ opacity: on ? 1 : 0.6 }} />
            <Text numberOfLines={1} style={{ color: on ? c.accent : c.soft, fontSize: wide || tabs.length > 5 ? 13 : 14, fontWeight: on ? '800' : '600' }}>{t.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
  const back = (
    <Pressable ref={backSpot} onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
      <Text numberOfLines={1} style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>{wide ? '‹ Back' : '‹ Lessons'}</Text>
    </Pressable>
  );
  const heading = <Text accessibilityRole="header" numberOfLines={1} style={{ flex: wide ? undefined : 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: wide ? 'left' : 'right', paddingRight: 8, ...(wide ? { paddingLeft: 16, paddingTop: 8 } : {}) }}>{title}</Text>;
  const rail = wide && <View key="top" style={{ width: RAIL, borderRightWidth: 1, borderColor: c.line, paddingBottom: bottom, backgroundColor: c.page, zIndex: 20 }}>{back}<Counters c={c} spot="lesson-counters" small stacked far={120} />{bar}</View>;
  return (
    <WideFrame.Provider value={wide ? { rail, bottom, edge } : null}>
      <View style={wide ? { flex: 1, flexDirection: 'row' } : { flex: 1, width, alignSelf: 'center' }}>
        {wide
          ? !full && rail
          : <View key="top" style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8, zIndex: 20 }}>{back}{heading}<Counters c={c} spot="lesson-counters" small far={Math.min(260, Math.round(height * 0.4))} /></View>}
        {wide ? !full && beside && <View key="fixed" style={{ width, paddingBottom: bottom + 8 }}>
          <ScrollView style={{ flex: 1 }}>{heading}{showStage && stage}{!current.quiet && status}</ScrollView>
          {!current.quiet && transport}
        </View> : <View key="fixed">{fixed}</View>}
        <View key="panel" style={{ flex: 1, borderColor: c.line, ...(wide ? { borderLeftWidth: full || !beside ? 0 : 1 } : { borderTopWidth: 1, marginTop: stage && !current.alone ? 8 : 0 }), ...(full ? { marginLeft: -edge.left, marginRight: -edge.right } : {}) }}>
          {tabs.filter((t) => visited.includes(t.key) || t.key === current.key).map((t) => (
            <Keep key={t.key} visible={t.key === current.key} fill={t.fill} render={t.render} />
          ))}
        </View>
        {!wide && <View key="bar">{bar}</View>}
      </View>
    </WideFrame.Provider>
  );
}
