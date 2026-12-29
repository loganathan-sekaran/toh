// Small movements that tie the screens together: something that rises into place, a page that
// slides in, a bar that grows, and the opening when the app starts. All of them stand still
// if the device or the Settings screen asks for calm.
import { useCallback, useContext, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Animated, Easing, Platform, Pressable, Text, View, useWindowDimensions } from 'react-native';
import { Mascot, OnScreen, useMayMove } from './Mascot';
import { hush, say } from './narrator';
import { Prop } from './Prop';
import { MOVES } from './core/transitions';
import { greets } from './core/mute';
import { APP } from './core/names';
import { sound, soundsOn } from './sounds';
import { useName } from './useName';
import { useStored } from './store';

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

// ---- One screen gives way to another (see core/transitions.js).
// `const [shift, go] = useShift()`: `go('turn')` plays the sound of that move and starts it in every <Shift>
// that is given `shift`. It is called where the content changes, so that the new content is what moves in.
export function useShift() {
  const [shift, setShift] = useState(null);
  const go = useCallback((name) => { if (!name) return; if (MOVES[name].sound) sound(MOVES[name].sound); setShift((old) => ({ name, n: old ? old.n + 1 : 1 })); }, []);
  return [shift, go];
}
// The style of a move at `v`, which runs from 0 to 1.
const moving = (v, move, width) => {
  const at = (from, to) => v.interpolate({ inputRange: [0, 1], outputRange: [from, to] });
  return { opacity: v.interpolate({ inputRange: [0, 0.6], outputRange: [0, 1], extrapolate: 'clamp' }), transform: [{ translateX: at(move.x * width, 0) }, { translateY: at(move.y, 0) }, { scale: at(move.scale, 1) }] };
};
const starts = (v, move) => (move.spring ? Animated.spring(v, { toValue: 1, friction: 6, tension: 80, useNativeDriver: NATIVE }) : Animated.timing(v, { toValue: 1, duration: move.ms, easing: OUT, useNativeDriver: NATIVE }));

export function Shift({ shift, children, style }) {
  const may = useMayMove(), { width } = useWindowDimensions(), v = useRef(new Animated.Value(1)).current;
  // before it is painted, so that the new content is never seen standing at its place first
  useLayoutEffect(() => {
    if (!shift || !may) { v.setValue(1); return undefined; }
    v.setValue(0);
    const run = starts(v, MOVES[shift.name]);
    run.start();
    return () => run.stop();
  }, [shift && shift.n]);
  return <View style={[{ flex: 1, overflow: 'hidden' }, style]}><Animated.View style={[{ flex: 1 }, moving(v, MOVES[shift ? shift.name : 'open'], Math.min(width, 720))]}>{children}</Animated.View></View>;
}

// A whole screen, which moves in when it opens: `move` says how. `quiet` leaves out the very first time.
export function Page({ open, move = 'open', quiet = false, children }) {
  const may = useMayMove(), { width } = useWindowDimensions(), v = useRef(new Animated.Value(quiet || !may ? 1 : 0)).current, before = useRef(false);
  useLayoutEffect(() => {
    if (!open) return undefined;
    const still = !may || (quiet && !before.current);
    before.current = true;
    if (still) { v.setValue(1); return undefined; }
    v.setValue(0);
    const run = starts(v, MOVES[move]);
    run.start();
    return () => { run.stop(); v.setValue(1); };
  }, [open]);
  return (
    <OnScreen.Provider value={open}>
      <Animated.View style={[{ flex: 1, display: open ? 'flex' : 'none' }, moving(v, MOVES[move], Math.min(width, 720))]}>{children}</Animated.View>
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
// lands letter by letter. He says who he is, in a bubble and, if the voice is on, aloud. The
// first time he takes a little longer. A tap skips it.
const NODES = [[0.12, 0.14], [0.36, 0.08], [0.66, 0.12], [0.9, 0.2], [0.08, 0.86], [0.34, 0.93], [0.64, 0.9], [0.91, 0.82]], WIRES = [[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7]];
const DOTS = ['#35c7bd', '#ffc93c', '#ff7d92', '#8fb8ff'];
const spring = (v, delay, tension = 70) => Animated.sequence([Animated.delay(delay), Animated.spring(v, { toValue: 1, friction: 5.5, tension, useNativeDriver: NATIVE })]);

export function Opening({ width, height, onShown, onDone, onGone, c }) {
  const may = useMayMove(), [gone, setGone] = useState(false), over = useRef(false);
  const [settings] = useStored('settings'), [met, meet] = useStored('met'), first = useRef(met.times === 0).current, { called } = useName(), hello1 = called ? `Hello, ${called}!` : 'Hello! I am Professor Pico.', hello2 = called ? 'It is me, Professor Pico.' : first ? 'Let us find out how AI learns.' : null;
  const parts = useRef({ who: new Animated.Value(0), letters: [...APP].map(() => new Animated.Value(0)), line: new Animated.Value(0), bubble: new Animated.Value(0), nodes: NODES.map(() => new Animated.Value(0)), out: new Animated.Value(0) }).current;
  const leave = () => {
    if (over.current) return;
    over.current = true; onDone(); hush();
    Animated.timing(parts.out, { toValue: 1, duration: may ? 380 : 120, easing: Easing.in(Easing.quad), useNativeDriver: NATIVE }).start(() => { setGone(true); onGone(); });
  };
  useEffect(() => {
    const all = [parts.who, ...parts.letters, parts.line, parts.bubble, ...parts.nodes];
    if (!may) all.forEach((v) => v.setValue(1));
    else {
      Animated.parallel([
        ...parts.nodes.map((v, i) => spring(v, 60 * i, 50)), spring(parts.who, 150),
        ...parts.letters.map((v, i) => spring(v, 560 + 455 / (APP.length - 1) * i, 110)),
        Animated.timing(parts.line, { toValue: 1, duration: 400, delay: 1250, useNativeDriver: NATIVE }), spring(parts.bubble, 700, 90),
      ]).start();
    }
    meet({ times: met.times + 1 });
    // The tune is written for the letters as they land. His words wait for its last chord.
    const tune = may && soundsOn() ? 900 : 0;
    if (tune) sound('start');
    // The home screen comes when the picture has been seen and he has finished his greeting,
    // however long the name and however slow the voice. A browser speaks only after the first
    // tap, so there the bubble has to do.
    const words = [hello1, hello2].filter(Boolean).join(' '), aloud = greets(settings) && Platform.OS !== 'web';
    let seen = false, said = !aloud, guard = null;
    const go = () => { if (seen && said) leave(); };
    const done = (pause) => { if (said) return; clearTimeout(guard); guard = setTimeout(() => { said = true; go(); }, pause); };
    const hello = setTimeout(() => {
      if (!aloud || over.current) return; // skipped with a tap before he began: then he says nothing over the home screen
      // a device without a voice never says that it began or ended, so nothing waits forever
      guard = setTimeout(() => done(0), 5000);
      say(words, settings, { onStart: () => { clearTimeout(guard); guard = setTimeout(() => done(0), 4000 + 300 * words.length); }, onDone: () => done(450), onError: () => done(0) });
    }, 700 + tune);
    const timer = setTimeout(() => { seen = true; go(); }, (first ? 5200 : may ? 3200 : 1800) + tune);
    return () => { clearTimeout(timer); clearTimeout(hello); clearTimeout(guard); };
  }, []);
  if (gone) return null;
  const at = (v, from, to = 0) => v.interpolate({ inputRange: [0, 1], outputRange: [from, to] }), title = Math.min(46, Math.floor((width - 32) / (0.6 * APP.length))), big = Math.min(width * 0.62, height * 0.36, 300), full = { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0 };
  return (
    <Animated.View onLayout={onShown} style={[full, { backgroundColor: c.hero, opacity: at(parts.out, 1), transform: [{ scale: at(parts.out, 1, 1.12) }] }]}>
      <Pressable onPress={leave} accessibilityRole="button" accessibilityLabel={`${APP}. ${hello1} Continue`} style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}>
        <View pointerEvents="none" style={full}>
          {WIRES.map(([a, b], i) => {
            const x1 = NODES[a][0] * width, y1 = NODES[a][1] * height, x2 = NODES[b][0] * width, y2 = NODES[b][1] * height, long = Math.hypot(x2 - x1, y2 - y1);
            return <Animated.View key={i} style={{ position: 'absolute', left: (x1 + x2) / 2 - long / 2, top: (y1 + y2) / 2 - 1, width: long, height: 2, backgroundColor: '#ffffff', opacity: at(parts.nodes[b], 0, 0.22), transform: [{ rotate: `${Math.atan2(y2 - y1, x2 - x1)}rad` }] }} />;
          })}
          {/* three props from the lessons, in the corners */}
          {[['rocket', 0.8, 0.15, 3], ['lab', 0.16, 0.8, 4], ['nextword', 0.82, 0.82, 7]].map(([name, x, y, i]) => <Animated.View key={name} style={{ position: 'absolute', left: x * width - 46, top: y * height - 46, transform: [{ scale: parts.nodes[i] }] }}><Prop name={name} size={92} rounds={4} /></Animated.View>)}
          {NODES.map(([x, y], i) => ![3, 4, 7].includes(i) && <Animated.View key={i} style={{ position: 'absolute', left: x * width - 9, top: y * height - 9, width: 18, height: 18, borderRadius: 9, backgroundColor: DOTS[i % 4], transform: [{ scale: parts.nodes[i] }] }} />)}
        </View>
        <Animated.View style={{ opacity: parts.bubble.interpolate({ inputRange: [0, 0.4], outputRange: [0, 1], extrapolate: 'clamp' }), transform: [{ scale: at(parts.bubble, 0.5, 1) }], alignItems: 'center', marginBottom: 6 }}>
          <View style={{ backgroundColor: '#ffffff', borderRadius: 22, paddingHorizontal: 20, paddingVertical: 12, maxWidth: Math.min(width - 48, 340) }}>
            <Text style={{ color: c.heroInk, fontSize: 21, lineHeight: 27, fontWeight: '800', textAlign: 'center' }}>{hello1}</Text>
            {!!hello2 && <Text style={{ color: '#4d4d5c', fontSize: 16, lineHeight: 22, textAlign: 'center' }}>{hello2}</Text>}
          </View>
          <View style={{ width: 20, height: 20, backgroundColor: '#ffffff', transform: [{ rotate: '45deg' }], marginTop: -11, borderRadius: 3 }} />
        </Animated.View>
        <Animated.View style={{ opacity: parts.who.interpolate({ inputRange: [0, 0.3, 1], outputRange: [0, 1, 1], extrapolate: 'clamp' }), transform: [{ translateY: at(parts.who, 90) }, { scale: at(parts.who, 0.4, 1) }] }}><Mascot pose="wave" size={big} /></Animated.View>
        <View style={{ flexDirection: 'row', marginTop: 14 }}>
          {[...APP].map((letter, i) => <Animated.View key={i} style={{ opacity: parts.letters[i].interpolate({ inputRange: [0, 0.4], outputRange: [0, 1], extrapolate: 'clamp' }), transform: [{ translateY: at(parts.letters[i], -46) }] }}><Text style={{ color: '#ffffff', fontSize: title, lineHeight: title * 1.18, fontWeight: '800', minWidth: letter === ' ' ? title * 0.3 : 0 }}>{letter}</Text></Animated.View>)}
        </View>
        <Animated.View style={{ opacity: parts.line }}><Text style={{ color: '#ffffff', fontSize: 18, marginTop: 4 }}>Learn how AI learns</Text></Animated.View>
      </Pressable>
    </Animated.View>
  );
}
