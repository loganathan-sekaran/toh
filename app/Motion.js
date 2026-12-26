// Small movements that tie the screens together: something that rises into place, a page that
// slides in, a bar that grows, and the opening when the app starts. All of them stand still
// if the device or the Settings screen asks for calm.
import { useContext, useEffect, useRef, useState } from 'react';
import { Animated, Easing, Platform, Pressable, Text, View } from 'react-native';
import { Mascot, OnScreen, useMayMove } from './Mascot';

const NATIVE = Platform.OS !== 'web', OUT = Easing.out(Easing.cubic);

// Rises and fades in when it first appears, and again whenever `when` changes.
export function Rise({ children, delay = 0, from = 18, when, style }) {
  const may = useMayMove(), v = useRef(new Animated.Value(may ? 0 : 1)).current;
  useEffect(() => {
    if (!may) { v.setValue(1); return undefined; }
    v.setValue(0);
    const run = Animated.timing(v, { toValue: 1, duration: 320, delay, easing: OUT, useNativeDriver: NATIVE });
    run.start();
    return () => run.stop();
  }, [when]);
  return <Animated.View style={[{ opacity: v, transform: [{ translateY: v.interpolate({ inputRange: [0, 1], outputRange: [from, 0] }) }] }, style]}>{children}</Animated.View>;
}

// A whole screen. It slides in when it opens: pages from the right, and the home screen from
// the left when you come back to it. `quiet` leaves out the very first time.
export function Page({ open, from = 1, quiet = false, children }) {
  const may = useMayMove(), v = useRef(new Animated.Value(quiet || !may ? 1 : 0)).current, before = useRef(false);
  useEffect(() => {
    if (!open) return undefined;
    const still = !may || (quiet && !before.current);
    before.current = true;
    if (still) { v.setValue(1); return undefined; }
    v.setValue(0);
    const run = Animated.timing(v, { toValue: 1, duration: 280, easing: OUT, useNativeDriver: NATIVE });
    run.start();
    return () => { run.stop(); v.setValue(1); };
  }, [open]);
  return (
    <OnScreen.Provider value={open}>
      <Animated.View style={{ flex: 1, display: open ? 'flex' : 'none', opacity: v.interpolate({ inputRange: [0, 1], outputRange: [0.2, 1] }), transform: [{ translateX: v.interpolate({ inputRange: [0, 1], outputRange: [70 * from, 0] }) }] }}>{children}</Animated.View>
    </OnScreen.Provider>
  );
}

// A bar that grows to its value, and grows on when the value changes.
export function Bar({ value, c, colour, height = 10, back }) {
  const seen = useContext(OnScreen), may = useMayMove(), v = useRef(new Animated.Value(may ? 0 : value)).current;
  useEffect(() => {
    if (!seen) return undefined;
    if (!may) { v.setValue(value); return undefined; }
    const run = Animated.timing(v, { toValue: value, duration: 700, delay: 150, easing: OUT, useNativeDriver: false });
    run.start();
    return () => run.stop();
  }, [value, seen]);
  return (
    <View style={{ height, borderRadius: height / 2, backgroundColor: back || c.panel, overflow: 'hidden' }}>
      <Animated.View style={{ height, borderRadius: height / 2, backgroundColor: colour || c.best, minWidth: value > 0 ? height : 0, width: v.interpolate({ inputRange: [0, 1], outputRange: ['0%', '100%'], extrapolate: 'clamp' }) }} />
    </View>
  );
}

// ---- The opening: a small network lights up, the Professor pops in and waves, and the name
// lands letter by letter. About two seconds. A tap skips it.
const NODES = [[0.12, 0.14], [0.36, 0.08], [0.66, 0.12], [0.9, 0.2], [0.08, 0.86], [0.34, 0.93], [0.64, 0.9], [0.91, 0.82]], WIRES = [[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7]];
const DOTS = ['#35c7bd', '#ffc93c', '#ff7d92', '#8fb8ff'];
const spring = (v, delay, tension = 70) => Animated.sequence([Animated.delay(delay), Animated.spring(v, { toValue: 1, friction: 5.5, tension, useNativeDriver: NATIVE })]);

export function Opening({ width, height, onShown, onDone }) {
  const may = useMayMove(), [gone, setGone] = useState(false), over = useRef(false);
  const parts = useRef({ who: new Animated.Value(0), letters: [...'AI Tutor'].map(() => new Animated.Value(0)), line: new Animated.Value(0), nodes: NODES.map(() => new Animated.Value(0)), out: new Animated.Value(0) }).current;
  const leave = () => {
    if (over.current) return;
    over.current = true; onDone();
    Animated.timing(parts.out, { toValue: 1, duration: may ? 380 : 120, easing: Easing.in(Easing.quad), useNativeDriver: NATIVE }).start(() => setGone(true));
  };
  useEffect(() => {
    const all = [parts.who, ...parts.letters, parts.line, ...parts.nodes];
    if (!may) all.forEach((v) => v.setValue(1));
    else {
      Animated.parallel([
        ...parts.nodes.map((v, i) => spring(v, 60 * i, 50)), spring(parts.who, 150),
        ...parts.letters.map((v, i) => spring(v, 560 + 65 * i, 110)),
        Animated.timing(parts.line, { toValue: 1, duration: 400, delay: 1250, useNativeDriver: NATIVE }),
      ]).start();
    }
    const timer = setTimeout(leave, may ? 2300 : 700);
    return () => clearTimeout(timer);
  }, []);
  if (gone) return null;
  const at = (v, from, to = 0) => v.interpolate({ inputRange: [0, 1], outputRange: [from, to] }), big = Math.min(width * 0.62, height * 0.36, 300), full = { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0 };
  return (
    <Animated.View onLayout={onShown} style={[full, { backgroundColor: '#3a2596', opacity: at(parts.out, 1), transform: [{ scale: at(parts.out, 1, 1.12) }] }]}>
      <Pressable onPress={leave} accessibilityRole="button" accessibilityLabel="AI Tutor. Continue" style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}>
        <View pointerEvents="none" style={full}>
          {WIRES.map(([a, b], i) => {
            const x1 = NODES[a][0] * width, y1 = NODES[a][1] * height, x2 = NODES[b][0] * width, y2 = NODES[b][1] * height, long = Math.hypot(x2 - x1, y2 - y1);
            return <Animated.View key={i} style={{ position: 'absolute', left: (x1 + x2) / 2 - long / 2, top: (y1 + y2) / 2 - 1, width: long, height: 2, backgroundColor: '#ffffff', opacity: at(parts.nodes[b], 0, 0.22), transform: [{ rotate: `${Math.atan2(y2 - y1, x2 - x1)}rad` }] }} />;
          })}
          {NODES.map(([x, y], i) => <Animated.View key={i} style={{ position: 'absolute', left: x * width - 9, top: y * height - 9, width: 18, height: 18, borderRadius: 9, backgroundColor: DOTS[i % 4], transform: [{ scale: parts.nodes[i] }] }} />)}
        </View>
        <Animated.View style={{ opacity: parts.who.interpolate({ inputRange: [0, 0.3, 1], outputRange: [0, 1, 1], extrapolate: 'clamp' }), transform: [{ translateY: at(parts.who, 90) }, { scale: at(parts.who, 0.4, 1) }] }}><Mascot pose="wave" size={big} /></Animated.View>
        <View style={{ flexDirection: 'row', marginTop: 14 }}>
          {[...'AI Tutor'].map((letter, i) => <Animated.View key={i} style={{ opacity: parts.letters[i].interpolate({ inputRange: [0, 0.4], outputRange: [0, 1], extrapolate: 'clamp' }), transform: [{ translateY: at(parts.letters[i], -46) }] }}><Text style={{ color: '#ffffff', fontSize: 46, lineHeight: 54, fontWeight: '800', minWidth: letter === ' ' ? 14 : 0 }}>{letter}</Text></Animated.View>)}
        </View>
        <Animated.View style={{ opacity: parts.line }}><Text style={{ color: '#ffffff', fontSize: 18, marginTop: 4 }}>Learn how AI learns</Text></Animated.View>
      </Pressable>
    </Animated.View>
  );
}
