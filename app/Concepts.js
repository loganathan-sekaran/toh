// A narrated walk through the ideas a lesson uses. Each idea has a moving picture, is read
// aloud, and shows the same words as a caption. It plays through by itself and can be
// paused, stepped, or muted.
import { useEffect, useRef, useState } from 'react';
import { Animated, Easing, Platform, Pressable, Text, View } from 'react-native';
import * as Speech from 'expo-speech';
import { Button } from './ui';

const ORANGE = '#ef8a2b';
const canSpeak = Platform.OS !== 'web' || (typeof window !== 'undefined' && 'speechSynthesis' in window);

// One clock for every picture: runs from 0 to 1 and starts again.
function useClock(ms = 4200) {
  const clock = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    const loop = Animated.loop(Animated.timing(clock, { toValue: 1, duration: ms, easing: Easing.linear, useNativeDriver: false }));
    loop.start();
    return () => loop.stop();
  }, [clock, ms]);
  return clock;
}
// Fully on around `at`, off elsewhere.
const pulse = (clock, at, width = 0.12) => clock.interpolate({
  inputRange: [Math.max(0, at - width), at, Math.min(1, at + width)].map((v, i) => v + i * 1e-4), outputRange: [0, 1, 0], extrapolate: 'clamp',
});

function Flow({ boxes, backwards, clock, c }) {
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 4 }}>
      {boxes.map((label, i) => {
        const order = backwards ? boxes.length - 1 - i : i, at = 0.1 + 0.8 * order / (boxes.length - 1);
        return (
          <View key={i} style={{ flexDirection: 'row', alignItems: 'center', gap: 4 }}>
            <View style={{ minWidth: 50, height: 50, borderRadius: 12, backgroundColor: c.panel, alignItems: 'center', justifyContent: 'center', overflow: 'hidden' }}>
              <Animated.View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: backwards ? ORANGE : c.best, opacity: pulse(clock, at) }} />
              <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', paddingHorizontal: 6 }}>{label}</Text>
            </View>
            {i < boxes.length - 1 && <Text style={{ color: c.soft, fontSize: 16 }}>{backwards ? '‹' : '›'}</Text>}
          </View>
        );
      })}
    </View>
  );
}

function Bars({ labels, from, to, clock, c }) {
  return (
    <View style={{ gap: 8, alignSelf: 'stretch' }}>
      {labels.map((label, i) => (
        <View key={label}>
          <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700' }}>{label}</Text>
          <View style={{ height: 14, borderRadius: 7, backgroundColor: c.panel, marginTop: 2 }}>
            <Animated.View style={{ height: 14, borderRadius: 7, backgroundColor: c.accent,
              width: clock.interpolate({ inputRange: [0, 0.15, 0.6, 1], outputRange: [from[i], from[i], to[i], to[i]].map((v) => `${Math.max(3, v * 100)}%`) }) }} />
          </View>
        </View>
      ))}
    </View>
  );
}

const SEVEN = ['00000000', '01111110', '00000110', '00001100', '00011000', '00110000', '00110000', '00000000'];
function Grid({ mode, clock, c }) {
  const cell = 13, size = cell * 8;
  // The path a window takes: across two rows of the picture, then back to the start.
  const stops = mode === 'blocks' ? [[0, 0], [2, 0], [4, 0], [6, 0], [6, 2], [4, 2], [2, 2], [0, 2]] : [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [5, 2], [4, 2], [3, 2], [2, 2], [1, 2], [0, 2]];
  const times = stops.map((_, i) => i / (stops.length - 1));
  const side = mode === 'window' ? 3 : mode === 'blocks' ? 2 : 1;
  return (
    <Animated.View style={{ width: size, height: size, backgroundColor: '#ffffff', borderRadius: 4,
      transform: [{ translateX: mode === 'nudge' ? clock.interpolate({ inputRange: [0, 0.3, 0.5, 0.8, 1], outputRange: [0, 0, cell, cell, 0] }) : 0 }] }}>
      {SEVEN.map((row, i) => (
        <View key={i} style={{ flexDirection: 'row' }}>
          {[...row].map((v, j) => <View key={j} style={{ width: cell, height: cell, backgroundColor: v === '1' ? '#12282c' : '#ffffff' }} />)}
        </View>
      ))}
      {mode !== 'nudge' && (
        <Animated.View style={{ position: 'absolute', width: cell * side, height: cell * side, borderWidth: 3, borderColor: ORANGE, borderRadius: 3,
          left: clock.interpolate({ inputRange: times, outputRange: stops.map((s) => s[0] * cell) }),
          top: clock.interpolate({ inputRange: times, outputRange: stops.map((s) => (s[1] + 1) * cell) }) }} />
      )}
    </Animated.View>
  );
}

function Cards({ count, clock, c }) {
  const picked = Math.floor(count * 0.6);
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6, justifyContent: 'center', maxWidth: 260 }}>
      {Array.from({ length: count }, (_, i) => (
        <View key={i} style={{ width: 34, height: 26, borderRadius: 6, backgroundColor: c.panel, overflow: 'hidden' }}>
          <Animated.View style={{ flex: 1, backgroundColor: i === picked ? c.best : c.accent, opacity: i === picked ? pulse(clock, 0.75, 0.2) : pulse(clock, 0.05 + 0.5 * i / count, 0.08) }} />
        </View>
      ))}
    </View>
  );
}

const PICTURES = { flow: Flow, bars: Bars, grid: Grid, cards: Cards };

export function Concepts({ concepts, c, active, onFinish }) {
  const [at, setAt] = useState(0);
  const [touring, setTouring] = useState(true); // plays through by itself
  const [sound, setSound] = useState(true);
  const clock = useClock();
  const concept = concepts[at], Picture = PICTURES[concept.picture.kind], last = at === concepts.length - 1;

  // Read the current idea aloud, then move on. Without a voice, the caption is given
  // time to be read before moving on.
  useEffect(() => {
    if (!active) return undefined;
    let timer = null, cancelled = false;
    let moved = false;
    const next = () => {
      if (cancelled || moved || !touring || last) return;
      moved = true;
      clearTimeout(timer);
      timer = setTimeout(() => setAt((i) => i + 1), 700);
    };
    const text = `${concept.term}. ${concept.say}`, readingTime = 75 * text.length;
    if (sound && canSpeak) {
      try { Speech.stop(); Speech.speak(text, { rate: 0.95, onDone: next }); } catch (e) { /* no voice here: the timer below carries on */ }
      // Some devices have a speech engine but no voice installed, and never say they are done.
      timer = setTimeout(next, readingTime + 4000);
    } else if (touring) timer = setTimeout(next, readingTime);
    return () => { cancelled = true; clearTimeout(timer); if (canSpeak) { try { Speech.stop(); } catch (e) { /* no voice here */ } } };
  }, [at, active, sound, touring]);

  const go = (step) => { setTouring(false); setAt((i) => Math.max(0, Math.min(concepts.length - 1, i + step))); };
  return (
    <View style={{ paddingHorizontal: 16, paddingTop: 12 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
        <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Idea {at + 1} of {concepts.length}</Text>
        <Pressable onPress={() => setSound(!sound)} role="switch" aria-checked={sound} accessibilityLabel="Voice"
          style={{ minHeight: 44, paddingHorizontal: 12, borderRadius: 22, justifyContent: 'center', backgroundColor: c.panel }}>
          <Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{sound && canSpeak ? 'Voice on' : 'Voice off'}</Text>
        </Pressable>
      </View>
      <View style={{ minHeight: 128, alignItems: 'center', justifyContent: 'center', marginTop: 6 }} accessible accessibilityRole="image" accessibilityLabel={concept.picture.note}>
        <Picture {...concept.picture} clock={clock} c={c} />
        <Text style={{ color: c.soft, fontSize: 13, marginTop: 6 }}>{concept.picture.note}</Text>
      </View>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 20, lineHeight: 25, fontWeight: '800', marginTop: 8 }}>{concept.term}</Text>
      <Text accessibilityLiveRegion="polite" style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 4 }}>{concept.say}</Text>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Where to see it: {concept.see}</Text>
      <View style={{ flexDirection: 'row', gap: 8, marginTop: 12 }}>
        <Button c={c} grow title="‹ Previous" disabled={at === 0} onPress={() => go(-1)} />
        {last
          ? <Button c={c} main grow title="Start" onPress={onFinish} />
          : <Button c={c} main grow title={touring ? 'Pause' : 'Play'} onPress={() => setTouring(!touring)} />}
        <Button c={c} grow title="Next ›" disabled={last} onPress={() => go(1)} />
      </View>
    </View>
  );
}
