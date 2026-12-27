// Shows the scene of the sentence that Pico is saying. Things come in and change at their word.
// The models are made in Blender by scripts/make_models.py, and the films, which show an idea at work,
// by scripts/make_films.py. core/stage.js says who is where, and scenes/ holds the scenes.
import { useContext, useEffect, useMemo, useRef, useState } from 'react';
import { Animated, Easing, Image, Platform, Text, View } from 'react-native';
import { actorsAt, between, sentencesOf } from './core/stage';
import { REELS } from './films';
import { Mascot, OnScreen, useMayMove } from './Mascot';
import { MODELS } from './models';

const TONES = { teal: '#1c9c94', orange: '#ef8a2b', blue: '#2f7de1', purple: '#8f56c4', pink: '#d9447f', yellow: '#f2c230', green: '#1f9d63', red: '#e2513b', navy: '#24356b', grey: '#7c9094' };
const INK = { yellow: '#12282c', orange: '#12282c' }; // dark letters on the light tones
const NATIVE = Platform.OS !== 'web';
const SOFT = Easing.out(Easing.cubic), PLAIN = Easing.inOut(Easing.cubic);
// Where something comes from, in parts of the stage, and how big it is before it is there.
// What the scene opens with glides in from the right, as if the view moved on. The rest comes in at its word.
// Between two ideas it moves up instead, like a new page.
const AWAY = 26;
const ENTER = { on: { x: AWAY }, page: { y: 16, s: 0.8 }, pop: { s: 0.3 }, left: { x: -30 }, right: { x: 30 }, up: { y: 22 }, down: { y: -22 }, fade: {}, stamp: { s: 1.9 } };

// What stands on the ground has a soft shadow below it.
const STANDS = /^(child|girl|writer|cat|dog|laptop|speaker|safe|house|boat|wolf|goat|horse|cabbage|hay|scales|shelf|book|library|forger|detective|doctor|nurse|shopper|globe|city|stop|hourglass|marble|apple|strawberry|shop|bag|pit|server|phone|tree|snail|bus|car|trash|layers|crumbs|flag|stairs|tower\d|padlock|calculator|machine|broom|snake|camera|\w+_(white|black|grey))$/;
function Shadow({ wide }) {
  return <View style={{ position: 'absolute', bottom: -wide * 0.4, left: wide * 0.1, width: wide * 0.8, height: wide * 0.8, borderRadius: wide, backgroundColor: '#0b2024', opacity: 0.1, transform: [{ scaleY: 0.13 }] }} />;
}

// Plays the sheet of pictures of a film, over and over while it is to be seen. Without movement it
// shows the moment that says most, near the end.
const ACROSS = 6;
function Reel({ name, size, moving }) {
  const [source, shape, count] = REELS[name], seen = useContext(OnScreen), wide = size * Math.min(1, shape), tall = size * Math.min(1, 1 / shape);
  const [frame, setFrame] = useState(moving ? 0 : Math.floor(count * 0.75)), down = Math.ceil(count / ACROSS);
  useEffect(() => {
    if (!moving) { setFrame(Math.floor(count * 0.75)); return undefined; }
    if (!seen) return undefined;
    const timer = setInterval(() => setFrame((k) => (k + 1) % count), 105);
    return () => clearInterval(timer);
  }, [name, moving, seen]);
  return (
    <View style={{ width: wide, height: tall }}>
      {name === 'machine' && <Shadow wide={wide} />}
      <View style={{ width: wide, height: tall, overflow: 'hidden' }}>
        <Image source={source} fadeDuration={0} resizeMode="stretch" accessibilityIgnoresInvertColors
          style={{ position: 'absolute', width: wide * ACROSS, height: tall * down, left: -wide * (frame % ACROSS), top: -tall * Math.floor(frame / ACROSS) }} />
      </View>
    </View>
  );
}

// A value that goes from 0 to 1 again and again while `on`.
function useRound(on, ms, there = false) {
  const v = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    if (!on) { v.setValue(0); return undefined; }
    const step = (toValue, easing) => Animated.timing(v, { toValue, duration: ms, easing, useNativeDriver: NATIVE });
    const run = Animated.loop(there ? Animated.sequence([step(1, Easing.inOut(Easing.sin)), step(0, Easing.inOut(Easing.sin))]) : step(1, Easing.linear));
    run.start();
    return () => run.stop();
  }, [on]);
  return v;
}

// What things do by themselves while they are on the stage, always small and slow: `up` they breathe,
// `rock` they sway by so many degrees, `side` they go to and fro, `swell` they grow a little, `spin`
// they go round once in so many seconds. A glass searches, an eye looks about, a tool works.
const HABITS = [
  [/^glass$/, { side: 2.2, up: 1.6, ms: 1500 }], [/^eye$/, { side: 1.5, ms: 1100 }], [/^(wrench|scissors)$/, { rock: 14, ms: 700 }], [/^(gear|sun)$/, { spin: 14 }], [/^round_again$/, { spin: 7 }],
  [/^(bulb|gold_star|speaker)$/, { swell: 0.07, rock: 3, ms: 900 }], [/^question$/, { rock: 7, ms: 1300 }], [/^(boat|scales|flag|key)$/, { rock: 3, ms: 1500 }], [/^snail$/, { side: 3, ms: 2600 }],
  [/^(car|bus)$/, { up: 0.3, ms: 260 }], [/^(coin|envelope|marble|crown|dart)$/, { up: 1.2, ms: 1000 }], [/^(cat|dog|child|girl|writer|wolf|goat|horse|forger|detective|doctor|nurse|shopper)/, { up: 0.5, rock: 1.6, ms: 1500 }],
  [/^(knob|target|disc|ruler|cross|check|shades|exam|rules|photo_.*|tower\d|puzzle|world_map|gear_cracked|pie)$/, {}],
];
const habitOf = (name) => (HABITS.find(([who]) => who.test(name)) || [0, { up: 0.6, ms: 1800 }])[1];
function Standing({ name, source, wide, tall, unit, lies, moving }) {
  const { up = 0, rock = 0, side = 0, swell = 0, spin = 0, ms = 1500 } = habitOf(name), slow = ms + 23 * (name.length * 7 % 11);
  const to = useRound(moving && (up || rock || side || swell) > 0, slow, true), round = useRound(moving && spin > 0, spin * 1000);
  const go = (low, high) => (moving ? to.interpolate({ inputRange: [0, 1], outputRange: [low, high] }) : typeof low === 'string' ? '0deg' : low === -high ? 0 : low);
  return (
    <View style={{ width: wide, height: tall }}>
      {STANDS.test(name) && !lies && <Shadow wide={wide} />}
      <Animated.View style={{ transform: [{ translateX: go(-side * unit, side * unit) }, { translateY: go(0, -up * unit) }, { rotate: spin ? round.interpolate({ inputRange: [0, 1], outputRange: ['0deg', '360deg'] }) : go(`${-rock}deg`, `${rock}deg`) }, { scale: go(1, 1 + swell) }] }}>
        <Image source={source} style={{ width: wide, height: tall }} fadeDuration={0} accessibilityIgnoresInvertColors />
      </Animated.View>
    </View>
  );
}

// An arrow is drawn from its tail to its head. Then a light runs along it, the way things go.
function Arrow({ actor, colour, unit, drawn, moving }) {
  const long = actor.length * unit, head = 2.2 * unit, runs = moving && actor.length >= 9 && !actor.calm, along = useRound(runs, 1100 + 14 * actor.length);
  return (
    <Animated.View style={{ width: long, flexDirection: 'row', alignItems: 'center', transform: [{ rotate: `${actor.turn || 0}deg` }, { translateX: drawn.interpolate({ inputRange: [0, 1], outputRange: [-long / 2, 0] }) }, { scaleX: drawn.interpolate({ inputRange: [0, 1], outputRange: [0.02, 1] }) }] }}>
      <View style={{ flex: 1, height: 1.1 * unit, borderRadius: unit, backgroundColor: colour }} />
      <View style={{ width: 0, height: 0, borderTopWidth: head, borderBottomWidth: head, borderLeftWidth: head * 1.4, borderTopColor: 'transparent', borderBottomColor: 'transparent', borderLeftColor: colour }} />
      {runs && <Animated.View style={{ position: 'absolute', left: -1.1 * unit, width: 2.2 * unit, height: 2.2 * unit, borderRadius: 2 * unit, backgroundColor: '#ffffff', borderWidth: 0.5 * unit, borderColor: colour, opacity: along.interpolate({ inputRange: [0, 0.12, 0.8, 1], outputRange: [0, 1, 1, 0] }), transform: [{ translateX: along.interpolate({ inputRange: [0, 1], outputRange: [0, long - head] }) }] }} />}
    </Animated.View>
  );
}

function Shape({ actor, state, unit, c, fill, drawn, moving }) {
  const { kind, name, size, tone, w, h } = actor, colour = TONES[tone] || c.accent;
  if (kind === 'model') {
    const [source, shape] = MODELS[name], wide = size * unit * Math.min(1, shape), tall = size * unit * Math.min(1, 1 / shape);
    return <Standing name={name} source={source} wide={wide} tall={tall} unit={unit} lies={Math.abs(state.r) > 20} moving={moving && size > 9} />;
  }
  if (kind === 'loop') return <Reel name={name} size={size * unit} moving={moving} />;
  if (kind === 'pico') return <Mascot pose={name} size={size * unit} />;
  if (kind === 'text') return <Text style={{ color: tone ? colour : c.ink, fontSize: Math.max(12, size * unit), fontWeight: '800', textAlign: 'center' }}>{state.text}</Text>;
  if (kind === 'chip') {
    return (
      <View style={{ backgroundColor: colour, borderRadius: 1.8 * unit, paddingHorizontal: 2.2 * unit, paddingVertical: 1.1 * unit, borderBottomWidth: 0.7 * unit, borderBottomColor: '#0b202433' }}>
        <Text style={{ color: tone ? INK[tone] || '#ffffff' : c.onAccent || '#ffffff', fontSize: Math.max(12, size * unit), fontWeight: '800', textAlign: 'center' }}>{state.text}</Text>
      </View>
    );
  }
  if (kind === 'bar') {
    const round = actor.round ? h * unit : unit, full = fill.interpolate({ inputRange: [0, 1], outputRange: ['0%', '100%'], extrapolate: 'clamp' });
    return (
      <View style={{ width: w * unit, height: h * unit, borderRadius: round, backgroundColor: c.line, overflow: 'hidden', justifyContent: 'flex-end' }}>
        <Animated.View style={{ backgroundColor: colour, borderRadius: round, width: actor.up ? '100%' : full, height: actor.up ? full : '100%' }} />
      </View>
    );
  }
  if (kind === 'dot') {
    const wide = size * unit;
    return <View style={{ width: wide, height: wide, borderRadius: wide, overflow: 'hidden', backgroundColor: colour }}><Image source={MODELS[`ball_${tone}`][0]} style={{ position: 'absolute', left: -1, top: -1, width: wide + 2, height: wide + 2 }} fadeDuration={0} accessibilityIgnoresInvertColors /></View>;
  }
  if (kind === 'panel') return <View style={{ width: w * unit, height: h * unit, borderRadius: (actor.hollow ? 1 : 2.5) * unit, borderWidth: actor.hollow ? 3 : 2, borderColor: tone ? colour : c.line, backgroundColor: actor.hollow ? 'transparent' : actor.fill ? colour : c.page }} />;
  if (kind === 'line') {
    const long = actor.length * unit;
    return <Animated.View style={{ width: long, height: (actor.thick || 1.1) * unit, borderRadius: unit, backgroundColor: colour, transform: [{ rotate: `${actor.turn || 0}deg` }, { translateX: drawn.interpolate({ inputRange: [0, 1], outputRange: [-long / 2, 0] }) }, { scaleX: drawn.interpolate({ inputRange: [0, 1], outputRange: [0.02, 1] }) }] }} />;
  }
  if (kind === 'arrow') return <Arrow actor={actor} colour={colour} unit={unit} drawn={drawn} moving={moving} />;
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

// One thing on the stage. It goes smoothly to wherever `state` says. `page` is set when a new idea begins.
const FLAT = /^(glass|eye|shades|marble|cross|check|ruler)$/; // these slide
const HILL = { inputRange: [0, 0.25, 0.5, 0.75, 1] }, DRAWN = ['line', 'arrow'];
function Actor({ actor, state: said, here, gone, page, nth, unit, c, still, moving }) {
  // models are carried over in a small arc, unless the scene says how high
  const state = { hop: actor.kind === 'model' && !FLAT.test(actor.name) ? 4 : 0, ...said };
  const start = here ? 1 : 0, at = useRef(null), was = useRef(null);
  // lines and arrows are drawn in their place, everything else comes from somewhere
  const enter = useRef(DRAWN.includes(actor.kind) ? {} : ENTER[actor.how || (actor.on !== undefined ? (actor.name === 'cross' ? 'stamp' : 'pop') : page ? 'page' : 'on')]).current;
  if (!at.current) at.current = Object.fromEntries(Object.entries({ x: state.x, y: state.y, s: state.s, r: state.r, o: still ? start * state.o : 0, v: still ? state.v : actor.from && actor.from.v !== undefined ? actor.from.v : 0, there: still ? start : 0, hop: 1, beat: 1 }).map(([k, v]) => [k, new Animated.Value(v)]));
  const a = at.current;
  useEffect(() => {
    const goal = { x: state.x - (gone && !page ? AWAY : 0), y: state.y - (gone && page ? 16 : 0), s: state.s * (gone ? (page ? 0.8 : 0.92) : 1), r: state.r, o: here ? state.o : 0, there: here || gone ? 1 : 0, v: here || gone ? state.v : 0 };
    const old = was.current;
    was.current = { ...goal, beat: state.beat, text: state.text };
    if (still) { for (const k of Object.keys(goal)) a[k].setValue(goal[k]); return undefined; }
    const jumps = old && here && state.hop && Math.hypot(old.x - goal.x, old.y - goal.y) > 8, long = jumps ? 720 : 520;
    const to = (k, toValue, duration, easing, delay = 0) => Animated.timing(a[k], { toValue, duration, delay, easing, useNativeDriver: NATIVE && k !== 'v' });
    // what is there from the start comes in one after the other
    const wait = !old && here && actor.on === undefined ? Math.min(4, nth) * 70 : 0;
    const steps = Object.keys(goal).map((k) => to(k, goal[k], k === 'o' ? (gone ? 380 : 260) : k === 'v' ? 800 : k === 'there' ? 560 : long, k === 'there' && here ? SOFT : PLAIN, k === 'there' || k === 'o' ? wait : 0));
    if (jumps) { a.hop.setValue(0); steps.push(to('hop', 1, long, Easing.linear)); }
    if (old && (state.beat !== old.beat || state.text !== old.text)) { a.beat.setValue(0); steps.push(to('beat', 1, 600, Easing.linear)); }
    const run = Animated.parallel(steps);
    run.start();
    return () => run.stop();
  }, [state.x, state.y, state.s, state.r, state.o, state.v, state.beat, state.text, here, gone, still]);
  const from = (k) => a.there.interpolate({ inputRange: [0, 1], outputRange: [(enter[k] || 0) * unit, 0] });
  const grow = a.there.interpolate({ inputRange: [0, 1], outputRange: [enter.s || 1, 1] });
  const hill = (v, high) => v.interpolate({ ...HILL, outputRange: [0, 0.72 * high, high, 0.72 * high, 0] });
  // a box as big as the stage around the middle, so that things of any size stand on their point
  return (
    <Animated.View pointerEvents="none" style={{ position: 'absolute', left: -50 * unit, top: -30 * unit, width: 100 * unit, height: 60 * unit, alignItems: 'center', justifyContent: 'center', opacity: a.o,
      transform: [{ translateX: Animated.add(Animated.multiply(a.x, unit), from('x')) }, { translateY: Animated.add(Animated.add(Animated.multiply(a.y, unit), from('y')), hill(a.hop, -(state.hop || 0) * unit)) },
        { rotate: a.r.interpolate({ inputRange: [-3600, 3600], outputRange: ['-3600deg', '3600deg'] }) }, { scale: Animated.multiply(Animated.multiply(a.s, grow), Animated.add(1, hill(a.beat, 0.16))) }] }}>
      <Shape actor={actor} state={state} unit={unit} c={c} fill={a.v} drawn={a.there} moving={moving && here} />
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
  if (last.current.id !== id) last.current = { id, words, page: last.current.words !== words, before: last.current.seen ? last.current.seen.filter((a) => a.here) : [] };
  const seen = between(last.current.before, scene);
  last.current.seen = seen;
  return (
    <View onLayout={(e) => { const { width, height } = e.nativeEvent.layout; setRoom((r) => (r.width === width && r.height === height ? r : { width, height })); }} accessible accessibilityRole="image" accessibilityLabel={label} style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: c.panel, overflow: 'hidden' }}>
      {unit > 0 && <Lights step={n} idea={idea} unit={back} still={!may} />}
      <Animated.View style={{ position: 'absolute', left: whole.x - 50 * unit, top: whole.y - 30 * unit, width: 100 * unit, height: 60 * unit, transform: [{ translateX: move.x }, { translateY: move.y }, { scale: move.s }] }}>
        {unit > 0 && seen.map(({ key, ...rest }, nth) => <Actor key={key} {...rest} nth={nth} page={last.current.page} unit={unit} c={c} still={!may} moving={may} />)}
      </Animated.View>
    </View>
  );
}
