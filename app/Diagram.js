// A drawing of any model: its parts, what runs between them, and on each page only what is talked about. The parts stand
// on a field of 100 by 50. See meet/models.js for the models.
import { useContext, useEffect, useRef } from 'react';
import { Animated, Easing, Image, Text, View } from 'react-native';
import { Pixels, Plot } from './Plot';
import { HIGH, WIDE, boxOf, edgeOf, linesOf, sizeOf, sizeOfText } from './core/diagram';
import { MODELS } from './models';
import { OnScreen, useMayMove } from './Mascot';

export const OUT = '#2f7de1', BACK = '#d5402b';
const TONES = { blue: '#2f7de1', orange: '#ef8a2b', green: '#1f9d63', red: '#d5402b', purple: '#7a4fd0', teal: '#0f857c', grey: '#5f757a' };
const SEVEN = [...'0000000001111110000001100000110000011000001100000011000000000000'].map(Number);

export function Wire({ from, to, width = 3, colour, faint, head }) {
  const long = Math.hypot(to[0] - from[0], to[1] - from[1]), turn = `${Math.atan2(to[1] - from[1], to[0] - from[0])}rad`;
  return (
    <>
      <View style={{ position: 'absolute', left: (from[0] + to[0]) / 2 - long / 2, top: (from[1] + to[1]) / 2 - width / 2, width: long, height: width, borderRadius: width, backgroundColor: colour, opacity: faint ? 0.4 : 1, transform: [{ rotate: turn }] }} />
      {head && <View style={{ position: 'absolute', left: to[0] - 6, top: to[1] - 6, width: 12, height: 12, alignItems: 'center', justifyContent: 'center', transform: [{ rotate: turn }], opacity: faint ? 0.4 : 1 }}>
        <View style={{ width: 0, height: 0, marginLeft: -5, borderTopWidth: 6, borderBottomWidth: 6, borderLeftWidth: 9, borderTopColor: 'transparent', borderBottomColor: 'transparent', borderLeftColor: colour }} />
      </View>}
    </>
  );
}
// A ball that runs along a wire, once, when it appears.
export function Runner({ from, to, colour, big = 14, late = 0 }) {
  const t = useRef(new Animated.Value(0)).current;
  useEffect(() => { const run = Animated.timing(t, { toValue: 1, duration: 750, delay: late, easing: Easing.inOut(Easing.quad), useNativeDriver: false }); run.start(); return () => run.stop(); }, []);
  const at = (i) => t.interpolate({ inputRange: [0, 1], outputRange: [from[i] - big / 2, to[i] - big / 2] });
  return <Animated.View style={{ position: 'absolute', left: at(0), top: at(1), width: big, height: big, borderRadius: big, backgroundColor: colour, borderWidth: 2, borderColor: '#ffffff', opacity: t.interpolate({ inputRange: [0, 0.05, 0.85, 1], outputRange: [0, 1, 1, 0] }) }} />;
}

const Line = ({ children, size = 12, colour, bold = true }) => <Text numberOfLines={1} style={{ color: colour, fontSize: size, lineHeight: size + 4, fontWeight: bold ? '800' : '600', textAlign: 'center' }}>{children}</Text>;

// What stands in a part, by its kind.
const MAZE = (c) => ({ '#': c.ink, G: TONES.green, S: TONES.blue, P: TONES.red, x: TONES.orange });
function Inside({ p, text, c }) {
  const { w, h, names, rows } = sizeOf(p, text), tone = TONES[p.tone], size = sizeOfText(p);
  if (p.kind === 'round') return <View style={{ width: w, height: w, borderRadius: w, borderWidth: 3, borderColor: tone || c.soft, backgroundColor: c.page, alignItems: 'center', justifyContent: 'center' }}>{linesOf(text).map((l, i) => <Line key={i} size={size} colour={c.ink}>{l}</Line>)}</View>;
  if (p.kind === 'column') { const r = Math.min(w, h / p.n - 3); return <View style={{ height: h, justifyContent: 'space-evenly', alignItems: 'center' }}>{Array.from({ length: p.n }, (_, i) => <View key={i} style={{ width: r, height: r, borderRadius: r, backgroundColor: tone || c.soft }} />)}</View>; }
  if (p.kind === 'pixels') return <View style={{ borderRadius: 5, borderWidth: 1, borderColor: c.soft, opacity: p.pale ? 0.6 : 1 }}><Pixels values={SEVEN} size={w} /></View>;
  if (p.kind === 'dots') return <Plot c={{ ...c, panel: c.page }} size={w} lines={(p.line || []).slice(1).map((to, i) => ({ from: p.line[i], to, colour: c.ink, width: 3 }))} dots={p.dots.map(([x, y, group = 0, big]) => ({ x: [x, y], group, r: big ? 6 : 3, ring: big ? c.ink : undefined }))} />;
  if (p.kind === 'bars') return <View style={{ width: w }}>{p.bars.map(([name, v, best]) => (
    <View key={name} style={{ height: 18, flexDirection: 'row', alignItems: 'center', gap: 5 }}><Text numberOfLines={1} style={{ width: names, color: c.ink, fontSize: 12, lineHeight: 16, fontWeight: '700', textAlign: 'right' }}>{name}</Text><View style={{ height: 11, width: Math.max(3, (w - names - 5) * v), borderRadius: 3, backgroundColor: best ? TONES.green : tone || c.accent }} /></View>))}</View>;
  if (p.kind === 'words') { let at = 0; return <View style={{ alignItems: 'center' }}>{rows.map((row, i) => <View key={i} style={{ flexDirection: 'row', gap: 3, height: 21 }}>{row.map((word) => { const mark = (p.mark || []).includes(at++); return <View key={at} style={{ height: 19, borderRadius: 6, paddingHorizontal: 5, justifyContent: 'center', backgroundColor: mark ? TONES.orange : tone || c.ink }}><Line size={12} colour={mark ? '#12282c' : tone ? '#ffffff' : c.page}>{word}</Line></View>; })}</View>)}</View>; }
  if (p.kind === 'grid') { const side = w / p.rows[0].length; return <View style={{ borderWidth: 1, borderColor: c.soft }}>{p.rows.map((row, i) => <View key={i} style={{ flexDirection: 'row' }}>{[...row].map((v, j) => <View key={j} style={{ width: side, height: side, backgroundColor: MAZE(c)[v] || c.page, borderWidth: 0.5, borderColor: c.line }} />)}</View>)}</View>; }
  if (p.kind === 'picture') { const [source, shape] = MODELS[p.name]; return <Image source={source} style={{ width: w * Math.min(1, shape), height: w * Math.min(1, 1 / shape) }} fadeDuration={0} accessibilityIgnoresInvertColors />; }
  return <View style={{ width: w, height: h, borderRadius: 9, alignItems: 'center', justifyContent: 'center', backgroundColor: tone || c.page, borderWidth: tone ? 0 : 2, borderColor: c.soft }}>{linesOf(text).map((l, i) => <Line key={i} size={size} colour={p.tone === 'orange' ? '#12282c' : tone ? '#ffffff' : c.ink}>{l}</Line>)}</View>;
}

// `parts` is { id: { x, y, kind, label, text, tone ... } }, `wires` the ways that numbers take: [from, to].
export function Diagram({ model, page, at, wide, high, c }) {
  const seen = useContext(OnScreen), may = useMayMove(), scale = Math.min(wide / WIDE, high / HIGH, 1.25);
  const { parts, wires = [] } = page.own || model, lit = page.lit || Object.keys(parts), clear = (id) => lit.includes(id);
  const boxes = Object.fromEntries(Object.entries(parts).map(([id, p]) => [id, boxOf(p)])), edge = (a, b) => edgeOf(boxes[a], boxes[b]);
  const has = (list, a, b) => (list || []).some(([x, y]) => x === a && y === b);
  const ran = (list = [], colour) => list.map(([a, b], i) => <Runner key={`${at}-${colour}-${i}`} from={edge(a, b)} to={edge(b, a)} colour={colour} late={page.together ? 0 : i * 500} />);
  return (
    <View accessible accessibilityRole="image" accessibilityLabel={`A drawing of the model. ${lit.map((id) => [parts[id].label, linesOf(parts[id].text).join(' ')].filter(Boolean).join(': ')).filter(Boolean).join(', ')}`}
      style={{ width: wide, height: HIGH * scale, borderRadius: 10, backgroundColor: c.panel, overflow: 'hidden', alignItems: 'center', justifyContent: 'center' }}>
      <View style={{ width: WIDE, height: HIGH, transform: [{ scale }] }}>
        {wires.filter(([a, b]) => !has(page.back, b, a)).map(([a, b]) => <View key={`${a}-${b}`} pointerEvents="none" style={{ position: 'absolute', left: 0, top: 0, right: 0, bottom: 0, opacity: clear(a) && clear(b) ? 1 : 0.15 }}><Wire from={edge(a, b)} to={edge(b, a)} colour={has(page.run, a, b) ? OUT : c.soft} width={3} head /></View>)}
        {(page.back || []).map(([a, b]) => <Wire key={`back-${a}-${b}`} from={edge(a, b)} to={edge(b, a)} colour={BACK} width={4} head />)}
        {Object.entries(parts).map(([id, p]) => {
          const { x, y, h } = boxes[id];
          return (
            <View key={id} pointerEvents="none" style={{ position: 'absolute', left: x - 90, top: y - h / 2 - 16, width: 180, height: h + 32, alignItems: 'center', opacity: clear(id) ? 1 : 0.15 }}>
              <View style={{ height: 16 }}>{!!p.label && !p.under && <Line size={12} bold={false} colour={c.soft}>{p.label}</Line>}</View>
              <Inside p={p} text={p.text} c={c} />
              {!!p.label && p.under && <Line size={12} bold={false} colour={c.soft}>{p.label}</Line>}
            </View>
          );
        })}
        {seen && may && <>{ran(page.run, OUT)}{ran(page.back, BACK)}</>}
      </View>
    </View>
  );
}
