// The player under an idea: play and pause, a sentence back or on (back first begins the sentence he is
// in again, like the same button of a music player), a page back or on (a page is an
// idea), the speed, and a bar to drag through the whole lesson. The signs are drawn, so that they
// look the same on every device.
import { useEffect, useMemo, useRef, useState } from 'react';
import { PanResponder, Platform, Pressable, Text, View } from 'react-native';
import { SPEEDS, nextSpeed } from './core/voices';

const Arrow = ({ size, colour, left }) => <View style={{ width: 0, height: 0, borderTopWidth: size * 0.58, borderBottomWidth: size * 0.58, borderTopColor: 'transparent', borderBottomColor: 'transparent', ...(left ? { borderRightWidth: size, borderRightColor: colour } : { borderLeftWidth: size, borderLeftColor: colour }) }} />;
const Bar = ({ size, colour }) => <View style={{ width: size * 0.28, height: size * 1.16, borderRadius: 1.5, backgroundColor: colour }} />;

// Two arrows for a sentence, an arrow and a bar for a page.
function Side({ what, left, onPress, disabled, c, wide }) {
  const sign = what === 'Page' ? [<Arrow key="a" size={14} colour={c.ink} left={left} />, <Bar key="b" size={14} colour={c.ink} />] : [<Arrow key="a" size={12} colour={c.ink} left={left} />, <Arrow key="b" size={12} colour={c.ink} left={left} />];
  return (
    <Pressable onPress={onPress} disabled={disabled} accessibilityRole="button" accessibilityLabel={`${left ? 'Previous' : 'Next'} ${what.toLowerCase()}`}
      style={({ pressed }) => ({ flex: what === 'Page' ? 1 : 1.75, height: wide ? 52 : 58, borderRadius: 14, alignItems: 'center', justifyContent: 'center', gap: 5, backgroundColor: c.panel, opacity: disabled ? 0.4 : pressed ? 0.7 : 1 })}>
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 2 }}>{left ? [...sign].reverse() : sign}</View>
      <Text numberOfLines={1} style={{ color: c.soft, fontSize: 13, lineHeight: 16, fontWeight: '700' }}>{what}</Text>
    </Pressable>
  );
}

// The bar stands for the lesson: one step for each sentence, with a gap between the pages. `pages`
// are { name, stops }. `listen` is given a function that takes the sentence now being read. A drag
// shows where it would go, and goes there when it is let go.
function Scrub({ pages, at, listen, onGo, onStep, c }) {
  const [line, setLine] = useState(0), [drag, setDrag] = useState(null), wide = useRef(1), latest = useRef({});
  useEffect(() => { setLine(0); }, [at]);
  useEffect(() => { listen.current = setLine; return () => { listen.current = null; }; }, []);
  const total = pages.reduce((n, p) => n + p.stops, 0), before = (page) => pages.slice(0, page).reduce((n, p) => n + p.stops, 0);
  const find = (step) => { let page = 0, rest = step; while (rest >= pages[page].stops) rest -= pages[page++].stops; return { page, line: rest }; };
  const now = drag === null ? Math.min(total - 1, before(at) + line) : drag, spot = find(now), share = total > 1 ? now / (total - 1) : 0;
  latest.current = { total, onGo, find };
  const hands = useMemo(() => {
    const step = (e) => Math.max(0, Math.min(latest.current.total - 1, Math.round((e.nativeEvent.locationX - 12) / Math.max(1, wide.current - 24) * (latest.current.total - 1))));
    let last = 0;
    const move = (e) => { last = step(e); setDrag(last); }, end = () => { setDrag(null); const { page, line: to } = latest.current.find(last); latest.current.onGo(page, to); };
    return PanResponder.create({ onStartShouldSetPanResponder: () => true, onMoveShouldSetPanResponder: () => true, onPanResponderTerminationRequest: () => false, onPanResponderGrant: move, onPanResponderMove: move, onPanResponderRelease: end, onPanResponderTerminate: () => setDrag(null) });
  }, []);
  const web = Platform.OS === 'web' ? { tabIndex: 0, onKeyDown: (e) => { const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (by) { e.preventDefault(); onStep(by); } } } : {};
  return (
    <View {...hands.panHandlers} {...web} accessible role="slider" aria-label="Place in the lesson" aria-valuemin={1} aria-valuemax={total} aria-valuenow={now + 1} aria-valuetext={`Page ${spot.page + 1}, sentence ${spot.line + 1}`}
      accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]} onAccessibilityAction={(e) => onStep(e.nativeEvent.actionName === 'increment' ? 1 : -1)}
      onLayout={(e) => { wide.current = e.nativeEvent.layout.width; }} style={{ flex: 1, height: 44, justifyContent: 'center', touchAction: 'none', cursor: 'pointer' }}>
      <View pointerEvents="none" style={{ marginHorizontal: 12 }}>
        <View style={{ flexDirection: 'row', gap: 2 }}>{pages.map((p, i) => <View key={i} style={{ flex: i === pages.length - 1 ? Math.max(1, p.stops - 1) : p.stops, height: 7, borderRadius: 2, backgroundColor: i < spot.page ? c.accent : i === spot.page ? c.soft : c.line }} />)}</View>
        <View style={{ position: 'absolute', left: `${share * 100}%`, marginLeft: -11, top: -7.5, width: 22, height: 22, borderRadius: 11, backgroundColor: c.accent, borderWidth: 3, borderColor: c.page }} />
      </View>
      {drag !== null && <View pointerEvents="none" style={{ position: 'absolute', left: 0, right: 0, bottom: 42, alignItems: 'center' }}><Text numberOfLines={1} style={{ maxWidth: '100%', overflow: 'hidden', borderRadius: 10, backgroundColor: c.ink, color: c.page, fontSize: 14, fontWeight: '700', paddingHorizontal: 10, paddingVertical: 5 }}>{spot.page + 1}. {pages[spot.page].name}</Text></View>}
    </View>
  );
}

// `wide` puts everything in one row, for a phone on its side.
export function Player({ playing, onPlay, sentence, idea, first, last, rate, onRate, pages, at, listen, onGo, c, wide }) {
  const bar = <Scrub key="bar" pages={pages} at={at} listen={listen} onGo={onGo} onStep={sentence} c={c} />;
  const speed = (
    <Pressable key="speed" onPress={() => onRate(nextSpeed(rate))} accessibilityRole="button" accessibilityLabel={`Speed ${SPEEDS[rate] || SPEEDS.normal}. Change it`} style={({ pressed }) => ({ minWidth: 60, height: wide ? 44 : 40, borderRadius: 22, paddingHorizontal: 10, alignItems: 'center', justifyContent: 'center', backgroundColor: c.panel, opacity: pressed ? 0.7 : 1 })}>
      <Text style={{ color: c.ink, fontSize: 15, fontWeight: '800' }}>{SPEEDS[rate] || SPEEDS.normal}</Text>
    </Pressable>
  );
  const big = wide ? 56 : 66;
  const buttons = (
    <View key="buttons" style={{ flexDirection: 'row', alignItems: 'center', gap: 7, ...(wide ? { width: 360 } : {}) }}>
      <Side what="Page" left disabled={first} onPress={() => idea(-1)} c={c} wide={wide} />
      <Side what="Sentence" left onPress={() => sentence(-1)} c={c} wide={wide} />
      <Pressable onPress={onPlay} accessibilityRole="button" accessibilityLabel={playing ? 'Pause' : 'Play'}
        style={({ pressed }) => ({ width: big, height: big, borderRadius: 33, alignItems: 'center', justifyContent: 'center', backgroundColor: c.accent, transform: [{ scale: pressed ? 0.93 : 1 }] })}>
        {playing ? <View style={{ flexDirection: 'row', gap: 7 }}>{[0, 1].map((k) => <View key={k} style={{ width: 8, height: 26, borderRadius: 2.5, backgroundColor: c.onAccent }} />)}</View>
          : <View style={{ marginLeft: 6 }}><Arrow size={24} colour={c.onAccent} /></View>}
      </Pressable>
      <Side what="Sentence" onPress={() => sentence(1)} c={c} wide={wide} />
      <Side what="Page" disabled={last} onPress={() => idea(1)} c={c} wide={wide} />
    </View>
  );
  if (wide) return <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>{buttons}{bar}{speed}</View>;
  return <View><View style={{ flexDirection: 'row', alignItems: 'center', gap: 6, marginBottom: 2 }}>{bar}{speed}</View>{buttons}</View>;
}
