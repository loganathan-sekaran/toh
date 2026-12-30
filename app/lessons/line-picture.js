// The picture of "One neuron": the neuron itself with everything that goes through it, and below it the line that it
// draws and how the average miss falls. One correction is shown in seven parts (see `walk` in core/line.js).
import { useContext, useEffect, useRef, useState } from 'react';
import { Animated, Easing, Text, View } from 'react-native';
import { Plot } from '../Plot';
import { OnScreen, useMayMove } from '../Mascot';
import { short, sums, NAMES } from './neuron-words';

const OUT = '#2f7de1', BACK = '#d5402b', FRESH = '#1f9d63', TRUTH = '#ef8a2b';   // forwards, backwards, what is new, what is true
// Sizes 0.3 to 2.7 and prices 0 to 5 are spread over the square.
const X = (x) => (x - 1.5) / 1.2, Y = (y) => (y - 2.4) / 2.4;

function Wire({ from, to, width = 3, colour, faint }) {
  const long = Math.hypot(to[0] - from[0], to[1] - from[1]);
  return <View style={{ position: 'absolute', left: (from[0] + to[0]) / 2 - long / 2, top: (from[1] + to[1]) / 2 - width / 2, width: long, height: width, borderRadius: width, backgroundColor: colour, opacity: faint ? 0.35 : 1, transform: [{ rotate: `${Math.atan2(to[1] - from[1], to[0] - from[0])}rad` }] }} />;
}
// A ball that runs along a wire, once, when it appears.
function Runner({ from, to, colour, big = 14, late = 0 }) {
  const t = useRef(new Animated.Value(0)).current;
  useEffect(() => { const run = Animated.timing(t, { toValue: 1, duration: 750, delay: late, easing: Easing.inOut(Easing.quad), useNativeDriver: false }); run.start(); return () => run.stop(); }, []);
  const at = (i) => t.interpolate({ inputRange: [0, 1], outputRange: [from[i] - big / 2, to[i] - big / 2] });
  return <Animated.View style={{ position: 'absolute', left: at(0), top: at(1), width: big, height: big, borderRadius: big, backgroundColor: colour, borderWidth: 2, borderColor: '#ffffff', opacity: t.interpolate({ inputRange: [0, 0.05, 0.85, 1], outputRange: [0, 1, 1, 0] }) }} />;
}
// A label with its middle at a place.
function Tag({ at, lines, colour, ink = '#ffffff', wide = 92, size = 13, line }) {
  const high = lines.length * (size + 4) + 6;
  return (
    <View style={{ position: 'absolute', left: at[0] - wide / 2, top: at[1] - high / 2, width: wide, height: high, alignItems: 'center', justifyContent: 'center' }}>
      <View style={{ borderRadius: 8, paddingHorizontal: 7, paddingVertical: 2, backgroundColor: colour, borderWidth: line ? 2 : 0, borderColor: line }}>
        {lines.map((words, i) => <Text key={i} numberOfLines={1} style={{ color: ink, fontSize: size, lineHeight: size + 4, fontWeight: '800', textAlign: 'center' }}>{words}</Text>)}
      </View>
    </View>
  );
}
function Node({ at, r, colour, line, children }) {
  return <View style={{ position: 'absolute', left: at[0] - r, top: at[1] - r, width: 2 * r, height: 2 * r, borderRadius: r, backgroundColor: colour, borderWidth: 3, borderColor: line, alignItems: 'center', justifyContent: 'center' }}>{children}</View>;
}
const Words = ({ children, size = 12, colour, bold }) => <Text numberOfLines={1} style={{ color: colour, fontSize: size, lineHeight: size + 4, fontWeight: bold ? '800' : '600', textAlign: 'center' }}>{children}</Text>;
const Note = ({ at, wide = 90, size = 12, colour, children }) => <View style={{ position: 'absolute', left: at[0] - wide / 2, top: at[1] - (size + 4) / 2, width: wide }}><Words size={size} colour={colour}>{children}</Words></View>;

// The neuron with its two inputs. `part` says how far the correction is, `r` holds its numbers.
export function Neuron({ sim, wide, high, c, moving }) {
  const r = sim.round || sim.look(), part = sim.round ? sim.part : -1, k = Math.min(1, high / 168), small = wide < 330 || high < 140;
  const input = [wide * 0.1 + 6, Math.max(40, high * 0.27)], one = [wide * 0.1 + 6, high * 0.8], heart = [wide * 0.52, high * 0.5], out = [wide * 0.86, high * 0.27], truth = [wide * 0.86, high * 0.8];
  const ri = Math.max(23, 25 * k), ro = 19 * k, rh = 36 * k, along = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const wDone = part === 6, on = (n) => part >= n, back = part === 4 || part === 5, blame = part === 4 ? r.blame : r.slope, weight = wDone ? r.after.w : r.w, base = wDone ? r.after.b : r.b;
  const thick = (v) => Math.max(2, Math.min(9, 2 + 4 * Math.abs(v))), error = [out[0], (out[1] + truth[1]) / 2], key = `${sim.steps}-${part}`;
  const wireW = back ? BACK : wDone ? FRESH : on(1) ? OUT : c.soft, wireB = back ? BACK : wDone ? FRESH : on(2) ? OUT : c.soft, wireO = back ? BACK : on(2) && !wDone ? OUT : c.soft;
  const run = moving && part >= 0 ? [
    part === 0 && <Runner key={`${key}a`} from={[-10, input[1]]} to={input} colour={OUT} />,
    part === 1 && <Runner key={`${key}b`} from={input} to={heart} colour={OUT} />,
    part === 2 && <Runner key={`${key}c`} from={one} to={heart} colour={OUT} />,
    part === 2 && <Runner key={`${key}d`} from={heart} to={out} colour={OUT} late={650} />,
    part === 3 && <Runner key={`${key}e`} from={out} to={error} colour={BACK} />,
    part === 3 && <Runner key={`${key}f`} from={truth} to={error} colour={TRUTH} />,
    part === 4 && <Runner key={`${key}g`} from={error} to={heart} colour={BACK} big={16} />,
    part === 4 && <Runner key={`${key}h`} from={heart} to={input} colour={BACK} late={650} />,
    part === 4 && <Runner key={`${key}i`} from={heart} to={one} colour={BACK} late={650} />,
  ] : null;
  const told = part < 0 ? `A neuron with a weight of ${short(r.w)} and a base of ${short(r.b)}, before its first correction.`
    : `${NAMES[part]}. Size ${short(r.x)}, weight ${short(weight)}, base ${short(base)}, output ${short(r.guess)}, real price ${short(r.y)}, error ${short(r.error)}.`;
  return (
    <View accessible accessibilityRole="image" accessibilityLabel={told} style={{ width: wide, height: high, borderRadius: 10, backgroundColor: c.panel, overflow: 'hidden' }}>
      <Wire from={input} to={heart} width={thick(weight)} colour={wireW} faint={!on(1)} />
      <Wire from={one} to={heart} width={thick(base)} colour={wireB} faint={!on(2)} />
      <Wire from={heart} to={out} width={4} colour={wireO} faint={!on(2) || wDone} />
      <Wire from={out} to={truth} width={3} colour={on(3) && !wDone ? BACK : c.soft} faint={!on(3) || wDone} />
      {back && <Wire from={error} to={heart} width={3} colour={BACK} />}
      {run}
      <Node at={input} r={ri} colour={c.page} line={on(0) && !back && !wDone ? OUT : c.soft}><Words size={14} bold colour={c.ink}>{part < 0 ? '?' : short(r.x)}</Words></Node>
      <Note at={[input[0], Math.max(8, input[1] - ri - 9)]} colour={c.soft}>size</Note>
      <Node at={one} r={ro} colour={c.page} line={on(2) && !back && !wDone ? OUT : c.soft}><Words size={14} bold colour={c.ink}>1</Words></Node>
      {!small && <Note at={[one[0], one[1] + ro + 8]} colour={c.soft}>always 1</Note>}
      <Node at={heart} r={rh} colour={c.page} line={back ? BACK : wDone ? FRESH : on(1) ? OUT : c.soft}>
        {!small && <Words size={11} colour={c.soft}>{part === 1 ? 'so far' : 'adds up'}</Words>}
        <Words size={16} bold colour={c.ink}>{part < 1 ? '?' : part === 1 ? short(r.weighed) : short(r.guess)}</Words>
      </Node>
      <Tag at={along(input, heart, 0.48)} colour={wDone ? FRESH : back ? BACK : c.ink} ink={wDone || back ? '#ffffff' : c.page} wide={wide * 0.36} size={small ? 12 : 13}
        lines={back ? [`${part === 4 ? 'blame' : 'average'} ${short(blame.w)}`] : wDone ? [`${short(r.w)} → ${short(r.after.w)}`] : [`× ${short(r.w)}`]} />
      <Note at={[along(input, heart, 0.48)[0], along(input, heart, 0.48)[1] - 19]} colour={c.soft}>weight</Note>
      <Tag at={along(one, heart, 0.48)} colour={wDone ? FRESH : back ? BACK : c.ink} ink={wDone || back ? '#ffffff' : c.page} wide={wide * 0.36} size={small ? 12 : 13}
        lines={back ? [`${part === 4 ? 'blame' : 'average'} ${short(blame.b)}`] : wDone ? [`${short(r.b)} → ${short(r.after.b)}`] : [`+ ${short(r.b)}`]} />
      <Note at={[along(one, heart, 0.48)[0], along(one, heart, 0.48)[1] + 19]} colour={c.soft}>base (bias)</Note>
      <Tag at={out} colour={on(2) ? OUT : c.page} ink={on(2) ? '#ffffff' : c.soft} wide={wide * 0.27} size={15} lines={[on(2) ? short(r.guess) : '?']} />
      <Note at={[out[0], out[1] - 20]} colour={c.soft}>output</Note>
      <Tag at={truth} colour={on(3) ? TRUTH : c.page} ink={on(3) ? '#12282c' : c.soft} wide={wide * 0.27} size={15} lines={[on(3) ? short(r.y) : '?']} />
      <Note at={[truth[0], Math.min(high - 8, truth[1] + 20)]} colour={c.soft}>real price</Note>
      {on(3) && <Tag at={error} colour={BACK} wide={wide * 0.27} size={small ? 12 : 13} lines={[`error ${short(r.error)}`]} />}
    </View>
  );
}

// The line that these two numbers draw, over the houses. Pale lines show where it was before.
export function Draws({ sim, size, c, bare }) {
  const n = sim.settings.model === 'nearest' ? 60 : 1, lines = [], r = sim.inParts && sim.round, followed = r && sim.part < 5 ? sim.train[r.at] : null, trail = sim.trail || [];
  const straight = (w, b, colour, width) => ({ from: [X(0.3), Y(w * 0.3 + b)], to: [X(2.7), Y(w * 2.7 + b)], colour, width });
  if (!sim.broken) {
    // the first corrections move it most, so those stay to be seen
    if (sim.settings.model === 'neuron') for (const [w, b] of trail.filter((_, i) => [0, 1, 2, 4, 7].includes(i) && i < trail.length)) lines.push({ ...straight(w, b, c.soft, 1), dashed: true });
    for (const e of sim.train) {
      const p = sim.predict(e.x);
      if (Math.abs(p - e.y) > 0.02) lines.push({ from: [X(e.x), Y(e.y)], to: [X(e.x), Y(p)], colour: c.circles, width: followed === e || (r && sim.part === 5) ? 3 : 1 });
    }
    for (let i = 0; i < n; i++) { const a = 0.3 + 2.4 * i / n, b = 0.3 + 2.4 * (i + 1) / n; lines.push({ from: [X(a), Y(sim.predict(a))], to: [X(b), Y(sim.predict(b))], colour: c.accent }); }
  }
  return <Plot c={c} size={size} lines={lines} dots={sim.train.map((e) => ({ x: [X(e.x), Y(e.y)], group: 1, r: followed === e ? 7 : bare ? 3.5 : 4.5, ring: followed === e ? c.ink : undefined }))} {...(bare ? {} : { x: 'size', y: 'price' })}
    label={sim.broken ? 'Houses by size and price. The line has flown off the picture.' : 'Houses by size and price, with the line the model draws'} />;
}

// How far off it is on average, after each correction so far. The newest stands at the right.
export function Misses({ marks, wide, high, c }) {
  const room = Math.floor(wide / 5), all = marks.filter((m) => Number.isFinite(m.training)), shown = all.length > room ? all.filter((_, i) => i === all.length - 1 || i % Math.ceil(all.length / room) === 0) : all, first = all[0] ? all[0].training : 1, now = all[all.length - 1];
  const thousand = (v) => (v > 1e3 ? 'far too much' : `${Math.round(v * 100)} thousand`);
  return (
    <View accessible accessibilityLabel={`The average miss: ${thousand(first)} at the start, ${thousand(now.training)} now.`} style={{ width: wide, height: high }}>
      <Text numberOfLines={1} style={{ color: c.soft, fontSize: 12, lineHeight: 16, fontWeight: '600' }}>Average miss</Text>
      <Text numberOfLines={1} style={{ color: c.ink, fontSize: 16, lineHeight: 21, fontWeight: '800' }}>{thousand(now.training)}</Text>
      <View style={{ flex: 1, flexDirection: 'row', alignItems: 'flex-end', gap: 1, borderBottomWidth: 2, borderColor: c.soft, marginTop: 4, overflow: 'hidden' }}>
        {shown.map((m, i) => <View key={i} style={{ width: 4, height: `${Math.max(3, 100 * Math.min(1, m.training / first))}%`, borderRadius: 1, backgroundColor: i === shown.length - 1 ? c.accent : c.best }} />)}
      </View>
      <Text numberOfLines={1} style={{ color: c.soft, fontSize: 12, lineHeight: 16 }}>corrections →</Text>
    </View>
  );
}

export function Stage({ sim, marks, size, width, c, plain }) {
  const [room, setRoom] = useState(Math.min(width - 32, 460)), seen = useContext(OnScreen), may = useMayMove();
  if (plain || sim.settings.model !== 'neuron') return <Draws sim={sim} size={size} c={c} />;
  const wide = Math.min(room, 460), high = Math.round(Math.max(118, size * 0.58)), low = Math.round(Math.max(78, size * 0.46));
  return (
    <View onLayout={(e) => setRoom(e.nativeEvent.layout.width)} style={{ alignItems: 'center' }}>
      {sim.broken ? <Draws sim={sim} size={size} c={c} /> : (
        <>
          <Neuron sim={sim} wide={wide} high={high} c={c} moving={seen && may && sim.slow !== false} />
          <View style={{ width: wide, flexDirection: 'row', gap: 14, marginTop: 8 }}>
            <Draws sim={sim} size={low} c={c} bare />
            <Misses marks={marks} wide={wide - low - 14} high={low} c={c} />
          </View>
        </>
      )}
    </View>
  );
}

// The same correction written out, with the part that is shown marked.
export function Watch({ sim, c }) {
  if (!sim.inParts) return null;
  const r = sim.round || sim.look(), now = sim.round ? sim.part : -1;
  return (
    <View style={{ marginTop: 16 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>This correction in numbers</Text>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginBottom: 6 }}>Sizes are in hundreds of square metres, prices in hundreds of thousands. Blame is what others call the gradient. The numbers are rounded, so a last digit can be off by one.</Text>
      {sums(r).map(([part, name, sum], i) => (
        <View key={i} accessible accessibilityState={{ selected: part === now }} style={{ flexDirection: 'row', gap: 10, paddingHorizontal: 10, paddingVertical: 6, borderRadius: 8, backgroundColor: part === now ? c.panel : 'transparent' }}>
          <Text style={{ width: 118, color: part <= now ? c.ink : c.soft, fontSize: 14, lineHeight: 20, fontWeight: '700' }}>{name}</Text>
          <Text style={{ flex: 1, color: part <= now ? c.ink : c.soft, fontSize: 14, lineHeight: 20 }}>{part <= now ? sum : '...'}</Text>
        </View>
      ))}
    </View>
  );
}
