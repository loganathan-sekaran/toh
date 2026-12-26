// Shows the scene of the sentence that Pico is saying. Things come in and change at their word.
// The models and loops are made in Blender by scripts/make_models.py. core/stage.js says who is
// where, and scenes/ holds the scenes.
import { useEffect, useMemo, useRef, useState } from 'react';
import { Animated, Easing, Image, Platform, Text, View } from 'react-native';
import { actorsAt, between, sentencesOf } from './core/stage';
import { Film, Mascot, useMayMove } from './Mascot';
import { LOOPS, MODELS } from './models';

const TONES = { teal: '#1c9c94', orange: '#ef8a2b', blue: '#2f7de1', purple: '#8f56c4', pink: '#d9447f', yellow: '#f2c230', green: '#1f9d63', red: '#e2513b', navy: '#24356b', grey: '#7c9094' };
const INK = { yellow: '#12282c', orange: '#12282c' }; // dark letters on the light tones
const NATIVE = Platform.OS !== 'web';
const SOFT = Easing.out(Easing.cubic), PLAIN = Easing.inOut(Easing.cubic);
// Where something comes from, in parts of the stage, and how big it is before it is there.
// What the scene opens with glides in from the right, as if the view moved on. The rest comes in at its word.
const AWAY = 26;
const ENTER = { on: { x: AWAY }, pop: { s: 0.3 }, left: { x: -30 }, right: { x: 30 }, up: { y: 22 }, down: { y: -22 }, fade: {} };

function Shape({ actor, state, unit, c, fill, moving }) {
  const { kind, name, size, tone, w, h } = actor, colour = TONES[tone] || c.accent;
  if (kind === 'model') {
    const [source, shape] = MODELS[name], wide = size * unit * Math.min(1, shape), tall = size * unit * Math.min(1, 1 / shape);
    return <Image source={source} style={{ width: wide, height: tall }} fadeDuration={0} accessibilityIgnoresInvertColors />;
  }
  if (kind === 'loop') return <Film source={LOOPS[name]} size={size * unit} pace={90} rounds={moving ? 20 : 0} />;
  if (kind === 'pico') return <Mascot pose={name} size={size * unit} />;
  if (kind === 'text') return <Text style={{ color: tone ? colour : c.ink, fontSize: Math.max(12, size * unit), fontWeight: '800', textAlign: 'center' }}>{state.text}</Text>;
  if (kind === 'chip') {
    return (
      <View style={{ backgroundColor: colour, borderRadius: 1.8 * unit, paddingHorizontal: 2.2 * unit, paddingVertical: 1.1 * unit }}>
        <Text style={{ color: tone ? INK[tone] || '#ffffff' : c.onAccent || '#ffffff', fontSize: Math.max(12, size * unit), fontWeight: '800', textAlign: 'center' }}>{state.text}</Text>
      </View>
    );
  }
  if (kind === 'bar') {
    const full = fill.interpolate({ inputRange: [0, 1], outputRange: ['0%', '100%'], extrapolate: 'clamp' });
    return (
      <View style={{ width: w * unit, height: h * unit, borderRadius: unit, backgroundColor: c.line, overflow: 'hidden', justifyContent: 'flex-end' }}>
        <Animated.View style={{ backgroundColor: colour, borderRadius: unit, width: actor.up ? '100%' : full, height: actor.up ? full : '100%' }} />
      </View>
    );
  }
  if (kind === 'dot') return <View style={{ width: size * unit, height: size * unit, borderRadius: size * unit, backgroundColor: colour }} />;
  if (kind === 'panel') return <View style={{ width: w * unit, height: h * unit, borderRadius: (actor.hollow ? 1 : 2.5) * unit, borderWidth: actor.hollow ? 3 : 2, borderColor: tone ? colour : c.line, backgroundColor: actor.hollow ? 'transparent' : c.page }} />;
  if (kind === 'line') return <View style={{ width: actor.length * unit, height: (actor.thick || 1.1) * unit, borderRadius: unit, backgroundColor: colour, transform: [{ rotate: `${actor.turn || 0}deg` }] }} />;
  if (kind === 'arrow') {
    const head = 2.2 * unit;
    return (
      <View style={{ width: actor.length * unit, flexDirection: 'row', alignItems: 'center', transform: [{ rotate: `${actor.turn || 0}deg` }] }}>
        <View style={{ flex: 1, height: 1.1 * unit, borderRadius: unit, backgroundColor: colour }} />
        <View style={{ width: 0, height: 0, borderTopWidth: head, borderBottomWidth: head, borderLeftWidth: head * 1.4, borderTopColor: 'transparent', borderBottomColor: 'transparent', borderLeftColor: colour }} />
      </View>
    );
  }
  if (kind === 'grid') {
    const cell = size * unit / actor.rows.length;
    return (
      <View style={{ backgroundColor: '#ffffff', borderRadius: 3 }}>
        {actor.rows.map((row, i) => (
          <View key={i} style={{ flexDirection: 'row' }}>
            {[...row].map((ink, j) => (
              <View key={j} style={{ width: cell, height: cell, borderWidth: 0.5, borderColor: '#c9d6d8', alignItems: 'center', justifyContent: 'center', backgroundColor: actor.numbers ? '#ffffff' : ink === '1' ? '#12282c' : '#ffffff' }}>
                {actor.numbers && <Text style={{ fontSize: cell * 0.66, lineHeight: cell * 0.9, fontWeight: '700', color: ink === '1' ? '#c2410c' : '#7c9094' }}>{ink}</Text>}
              </View>
            ))}
          </View>
        ))}
      </View>
    );
  }
  return null;
}

// One thing on the stage. It goes smoothly to wherever `state` says.
function Actor({ actor, state, here, gone, unit, c, still, moving }) {
  const enter = ENTER[actor.how || (actor.on === undefined ? 'on' : 'pop')], start = here ? 1 : 0;
  // px and py are the way still to go when it comes in
  const at = useRef(null);
  if (!at.current) at.current = Object.fromEntries(Object.entries({ x: state.x, y: state.y, s: state.s, r: state.r, o: still ? start * state.o : 0, v: still ? state.v : actor.from && actor.from.v !== undefined ? actor.from.v : 0, there: still ? start : 0 }).map(([k, v]) => [k, new Animated.Value(v)]));
  const a = at.current;
  useEffect(() => {
    const goal = { x: state.x - (gone ? AWAY : 0), y: state.y, s: state.s * (gone ? 0.92 : 1), r: state.r, o: here ? state.o : 0, there: here || gone ? 1 : 0, v: here || gone ? state.v : 0 };
    if (still) { for (const k of Object.keys(goal)) a[k].setValue(goal[k]); return undefined; }
    const run = Animated.parallel(Object.keys(goal).map((k) => Animated.timing(a[k], {
      toValue: goal[k], duration: k === 'o' ? (gone ? 380 : 260) : k === 'v' ? 800 : 520, easing: k === 'there' && here ? SOFT : PLAIN, useNativeDriver: NATIVE && k !== 'v',
    })));
    run.start();
    return () => run.stop();
  }, [state.x, state.y, state.s, state.r, state.o, state.v, here, gone, still]);
  const from = (k) => a.there.interpolate({ inputRange: [0, 1], outputRange: [(enter[k] || 0) * unit, 0] });
  const grow = a.there.interpolate({ inputRange: [0, 1], outputRange: [enter.s || 1, 1] });
  // a box as big as the stage around the middle, so that things of any size stand on their point
  return (
    <Animated.View pointerEvents="none" style={{ position: 'absolute', left: -50 * unit, top: -30 * unit, width: 100 * unit, height: 60 * unit, alignItems: 'center', justifyContent: 'center', opacity: a.o,
      transform: [{ translateX: Animated.add(Animated.multiply(a.x, unit), from('x')) }, { translateY: Animated.add(Animated.multiply(a.y, unit), from('y')) },
        { rotate: a.r.interpolate({ inputRange: [-3600, 3600], outputRange: ['-3600deg', '3600deg'] }) }, { scale: Animated.multiply(a.s, grow) }] }}>
      <Shape actor={actor} state={state} unit={unit} c={c} fill={a.v} moving={moving && here} />
    </Animated.View>
  );
}

// Two soft lights behind the scene. They drift on with every sentence, so the view never stops dead
// between two scenes, and change their colour with the idea.
const LIGHTS = ['teal', 'orange', 'purple', 'blue', 'pink', 'yellow'];
function Lights({ step, idea, unit, still }) {
  const at = useRef(new Animated.Value(step)).current;
  useEffect(() => {
    if (still) { at.setValue(step); return undefined; }
    const run = Animated.timing(at, { toValue: step, duration: 1100, easing: PLAIN, useNativeDriver: NATIVE });
    run.start();
    return () => run.stop();
  }, [step, still]);
  const wave = (low, high) => at.interpolate({ inputRange: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], outputRange: Array.from({ length: 13 }, (_, k) => (k % 2 ? high : low) * unit), extrapolate: 'clamp' });
  const light = (tone, size, place, x, y) => <Animated.View style={{ position: 'absolute', width: size * unit, height: size * unit, borderRadius: size * unit, backgroundColor: TONES[tone], opacity: 0.06, ...place, transform: [{ translateX: x }, { translateY: y }] }} />;
  return <>{light(LIGHTS[idea % 6], 62, { left: -18 * unit, top: -22 * unit }, wave(0, 26), wave(0, 8))}{light(LIGHTS[(idea + 2) % 6], 50, { right: -14 * unit, bottom: -20 * unit }, wave(0, -30), wave(0, -10))}</>;
}

// `words` is the text of the idea, `scenes` the scene of each of its sentences. `listen` is given a
// function that takes how far the reading is, as a place in `words`: below 0 while the title is read.
// It fills the room it is given, to the edges. The scene itself keeps its shape and is as large as
// fits into `free`, the room without what is taken at each side: { left, right, top, foot }. While
// something lies over it, `now` is what is left, and the scene moves and shrinks into that.
export function Stage({ words, scenes, c, listen, label, idea = 0, free, now: left = free }) {
  const cuts = useMemo(() => sentencesOf(words), [words]), may = useMayMove();
  const [place, setPlace] = useState({ words, at: -1 }), [room, setRoom] = useState({ width: 0, height: 0 });
  useEffect(() => { listen.current = (at) => setPlace({ words, at }); return () => { listen.current = null; }; }, [words]);
  const at = place.words === words ? place.at : -1;
  let n = 0;
  while (n < cuts.length - 1 && at >= cuts[n + 1][0]) n++;
  const sentence = words.slice(...cuts[n]), fit = (r) => { const w = room.width - r.left - r.right, h = room.height - r.top - r.foot; return { unit: Math.max(0, Math.min(w / 100, h / 60, 12)), x: r.left + w / 2, y: r.top + h / 2 }; };
  const whole = fit(free), goal = fit(left), unit = whole.unit, back = Math.max(room.width / 100, room.height / 60);
  // without movement, the finished picture of the sentence
  const scene = actorsAt(scenes[n], sentence, may ? at - cuts[n][0] : sentence.length);
  const move = useRef({ x: new Animated.Value(0), y: new Animated.Value(0), s: new Animated.Value(1) }).current;
  const to = unit > 0 ? { x: goal.x - whole.x, y: goal.y - whole.y, s: Math.max(0.2, goal.unit / unit) } : { x: 0, y: 0, s: 1 };
  useEffect(() => {
    if (!may) { for (const k of Object.keys(to)) move[k].setValue(to[k]); return undefined; }
    const run = Animated.parallel(Object.keys(to).map((k) => Animated.timing(move[k], { toValue: to[k], duration: 260, easing: PLAIN, useNativeDriver: NATIVE })));
    run.start();
    return () => run.stop();
  }, [to.x, to.y, to.s, may]);
  // the scene before this one, as it was when it ended
  const last = useRef({ id: null, before: [], seen: null }), id = `${words}-${n}`;
  if (last.current.id !== id) last.current = { id, before: last.current.seen ? last.current.seen.filter((a) => a.here) : [] };
  const seen = between(last.current.before, scene);
  last.current.seen = seen;
  return (
    <View onLayout={(e) => { const { width, height } = e.nativeEvent.layout; setRoom((r) => (r.width === width && r.height === height ? r : { width, height })); }} accessible accessibilityRole="image" accessibilityLabel={label} style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: c.panel, overflow: 'hidden' }}>
      {unit > 0 && <Lights step={n} idea={idea} unit={back} still={!may} />}
      <Animated.View style={{ position: 'absolute', left: whole.x - 50 * unit, top: whole.y - 30 * unit, width: 100 * unit, height: 60 * unit, transform: [{ translateX: move.x }, { translateY: move.y }, { scale: move.s }] }}>
        {unit > 0 && seen.map(({ key, ...rest }) => <Actor key={key} {...rest} unit={unit} c={c} still={!may} moving={may} />)}
      </Animated.View>
    </View>
  );
}
