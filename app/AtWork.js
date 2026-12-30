// A model at work: the network itself while it learns, with one example that goes through it from the first correction to the
// last. What it shows comes from core/atwork.js. While it goes slowly, one part of a correction after the other lights up. When
// it goes fast, all of it is lit, and the lines and numbers change with every correction.
import { useContext, useMemo } from 'react';
import { Text, View } from 'react-native';
import { BACK, OUT, Runner, Wire } from './Diagram';
import { GROUPS, Pixels, Plot } from './Plot';
import { TOP, place } from './core/columns';
import { OnScreen, useMayMove } from './Mascot';

export const FRESH = '#1f9d63', TRUTH = '#ef8a2b', PLUS = '#0f857c', MINUS = '#8e5bd0';
const Name = ({ x, y, colour, children, wide = String(children).length * 6.6 + 6 }) => <Text numberOfLines={1} style={{ position: 'absolute', left: x - wide / 2, top: y, width: wide, textAlign: 'center', color: colour, fontSize: 11, lineHeight: 14, fontWeight: '600' }}>{children}</Text>;

function Tag({ x, y, w, h, size, text, colour, ink, line, fill, tint, bold = true }) {
  return (
    <View style={{ position: 'absolute', left: x - w / 2, top: y - h / 2, width: w, height: h, borderRadius: Math.min(8, h / 2.4), overflow: 'hidden', backgroundColor: colour, borderWidth: 2, borderColor: line, alignItems: 'center', justifyContent: 'center' }}>
      {fill !== undefined && <View style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${Math.round(100 * Math.max(0, Math.min(1, fill)))}%`, backgroundColor: tint, opacity: 0.45 }} />}
      <Text numberOfLines={1} style={{ color: ink, fontSize: size, lineHeight: Math.min(size + 3, h - 4), fontWeight: bold ? '800' : '600' }}>{text}</Text>
    </View>
  );
}

// The questions of a decision tree, from the top down. The field that is cut next is ringed.
function Grown({ view, part, wide, high, c }) {
  const { nodes, lines, deepest } = view.tree, size = 11, w = 54, h = Math.min(18, (high - 12) / (deepest + 1) - 3);
  const at = (n) => [Math.max(w / 2 + 3, Math.min(wide - w / 2 - 3, n.x * wide)), 6 + h / 2 + n.y * (high - 12 - h)];
  return (
    <>
      {lines.map(([a, b]) => <Wire key={`${a}-${b}`} from={at(nodes[a])} to={at(nodes[b])} width={2} colour={c.soft} faint />)}
      {nodes.map((n, i) => { const [x, y] = at(n), next = n.next && part >= 0; return n.text
        ? <Tag key={i} x={x} y={y} w={w} h={h} size={size} text={n.text} colour={c.ink} ink={c.page} line={c.ink} />
        : <View key={i} style={{ position: 'absolute', left: x - 8, top: y - 8, width: 16, height: 16, borderRadius: 8, backgroundColor: GROUPS[n.group], borderWidth: next ? 3 : 0, borderColor: c.ink, opacity: next || part < 0 || part === 3 ? 1 : 0.4 }} />; })}
      {nodes.length === 1 && <Name x={wide / 2} y={high / 2 + 12} colour={c.soft}>no question yet</Name>}
    </>
  );
}
// Dots with a line to the centre that they belong to.
function Joined({ sim, size, c }) {
  const lines = sim.belongs[0] < 0 ? [] : sim.points.map((p, i) => ({ from: p.x, to: sim.centres[sim.belongs[i]], colour: GROUPS[sim.belongs[i]], width: 1 }));
  return <Plot c={c} size={size} lines={lines} dots={[...sim.points.map((p, i) => ({ x: p.x, group: sim.belongs[i] < 0 ? 6 : sim.belongs[i], r: 3.5 })), ...sim.centres.map((x, k) => ({ x, group: k, r: 10, square: true, ring: c.ink, label: String(k + 1) }))]} label="Each dot is joined by a line to the centre of its group" />;
}

function Layers({ view, part, turn, wide, high, c, moving }) {
  const { layers, wires, was } = view, spot = useMemo(() => place(view, wide, high), [view, wide, high]), { columns, size, side, r } = spot;
  const live = part < 0, now = live ? { to: layers.length, error: true } : view.at[Math.min(part, view.at.length - 1)], reached = (k) => k < now.to, before = part > 0 ? view.at[part - 1].to : 0;
  const edge = (k, i, way) => { const s = columns[k].spots[i]; return [s.x + way * (s.w / 2 + 2), s.y]; };
  // how thick a line is: by its weight, or on the way back by its share of the blame, or by how far it moved
  const drawn = wires.map((list, k) => {
    const back = now.back && (now.back === true || k < now.back) && !(view.still && false), moved = now.change && was && was.wires[k] && was.wires[k].length === list.length ? list.map((w, i) => w.w - was.wires[k][i].w) : null;
    const value = list.map((w, i) => (back ? w.blame : moved ? moved[i] : w.w)), top = Math.max(1e-9, ...value.map(Math.abs));
    return list.map((w, i) => { const share = Math.abs(value[i]) / top; return { ...w, share, width: 1 + (list.length > 12 ? 3 : 5) * share, colour: back ? BACK : now.change && !(view.still || []).includes(k) ? FRESH : w.w < 0 ? MINUS : PLUS, clear: reached(k + 1) || (reached(k) && now.run) ? 0.25 + 0.75 * share : 0.12 }; });
  });
  const strong = (k) => drawn[k].slice().sort((a, b) => b.share - a.share).slice(0, 3).filter((w) => w.share > 0.05);
  const balls = []; if (moving && !live) {
    if (now.back) for (let k = (now.back === true ? wires.length : now.back) - 1, n = 0; k >= 0; k--, n++) for (const w of strong(k)) balls.push({ key: `b${k}-${w.i}-${w.j}`, from: edge(k + 1, w.j, -1), to: edge(k, w.i, 1), colour: BACK, late: n * 450 });
    else if (!now.change && !(now.error && before === now.to)) for (let k = Math.max(0, before - 1), n = 0; k < now.to - (now.run ? 0 : 1) && k < wires.length; k++, n++) for (const w of strong(k)) balls.push({ key: `f${k}-${w.i}-${w.j}`, from: edge(k, w.i, 1), to: edge(k + 1, w.j, -1), colour: OUT, late: n * 450 });
  }
  const last = columns[columns.length - 1], rightX = wide - side / 2 - 1, wordY = (y) => y;
  return (
    <>
      {drawn.map((list, k) => list.map((w) => <View key={`${k}-${w.i}-${w.j}`} pointerEvents="none" style={{ position: 'absolute', left: 0, top: 0, right: 0, bottom: 0, opacity: w.clear }}><Wire from={edge(k, w.i, 1)} to={edge(k + 1, w.j, -1)} width={w.width} colour={w.colour} /></View>))}
      {balls.map(({ key, ...ball }) => <Runner key={`${turn}-${part}-${key}`} {...ball} big={10} />)}
      {columns.map((col, k) => {
        const fresh = reached(k) && !live && k >= before && !now.error;
        return (
          <View key={k} pointerEvents="none" style={{ position: 'absolute', left: 0, top: 0, right: 0, bottom: 0 }}>
            <Name x={Math.max(col.name.length * 3.1 + 3, col.x)} y={2} colour={c.soft}>{col.name}</Name>
            {layers[k].nodes.map((n, i) => {
              const s = col.spots[i], on = reached(k) && !(n.late && !now.error), line = now.back && (now.back === true || k <= now.back) ? BACK : fresh ? OUT : n.right && now.error ? FRESH : c.soft;
              if (n.pixels) return <View key={i} style={{ position: 'absolute', left: s.x - s.w / 2, top: s.y - s.h / 2, borderWidth: 2, borderColor: line, opacity: on ? 1 : 0.2 }}><Pixels values={on ? n.pixels : n.pixels.map(() => 0)} size={s.w - 4} /></View>;
              if (n.text !== undefined) return <Tag key={i} {...s} size={size} text={on ? n.text : '?'} colour={c.page} ink={c.ink} line={line} fill={on ? n.fill : undefined} tint={n.right ? FRESH : TRUTH} />;
              return <View key={i} style={{ position: 'absolute', left: s.x - r, top: s.y - r, width: 2 * r, height: 2 * r, borderRadius: r, borderWidth: 2, borderColor: line, backgroundColor: c.page, overflow: 'hidden' }}>{on && <View style={{ flex: 1, backgroundColor: n.v < 0 ? MINUS : PLUS, opacity: Math.abs(n.v) }} />}</View>;
            })}
          </View>
        );
      })}
      {drawn.map((list, k) => k === 0 && (reached(1) || now.run) && list.filter((w) => w.tell).map((w) => { const a = edge(k, w.i, 1), b = edge(k + 1, w.j, -1), t = layers[k].nodes.length > 1 ? 0.3 : 0.7; return <View key={`t${k}-${w.i}-${w.j}`} style={{ position: 'absolute', left: a[0] + (b[0] - a[0]) * t - 21, top: a[1] + (b[1] - a[1]) * t - 7, width: 42, alignItems: 'center' }}><Text style={{ fontSize: 11, lineHeight: 14, fontWeight: '800', color: c.ink, backgroundColor: c.panel, paddingHorizontal: 2, borderRadius: 4 }}>{now.back && w.was ? w.was : w.tell}</Text></View>; }))}
      {side > 0 && <>
        {now.error && view.error && view.truth && <Wire from={[rightX, high - 34]} to={[rightX, TOP + 28]} width={2} colour={c.soft} faint />}
        {now.error && view.error && <Wire from={[last.x + last.w / 2 + 2, high / 2 + TOP / 2 - 4]} to={[rightX - side / 2 + 4, TOP + 16]} width={2} colour={view.calm ? FRESH : BACK} faint />}
        {view.error && <><Name x={rightX} y={2} colour={c.soft}>{view.error[0]}</Name><Tag x={rightX} y={TOP + 13} w={side - 4} h={23} size={size + 1} text={now.error ? view.error[1] : '?'} colour={now.error ? (view.calm ? FRESH : BACK) : c.page} ink={now.error ? '#ffffff' : c.soft} line={now.error ? (view.calm ? FRESH : BACK) : c.soft} /></>}
        {view.truth && <><Tag x={rightX} y={high - 32} w={side - 4} h={23} size={size + 1} text={now.error ? view.truth[1] : '?'} colour={now.error ? TRUTH : c.page} ink={now.error ? '#12282c' : c.soft} line={now.error ? TRUTH : c.soft} /><Name x={rightX} y={wordY(high - 18)} colour={c.soft}>{view.truth[0]}</Name></>}
      </>}
    </>
  );
}

export function AtWork({ view, sim, part, turn, wide, high, c }) {
  const seen = useContext(OnScreen), may = useMayMove(), told = part >= 0 ? view.say[Math.min(part, view.say.length - 1)] : `The model after ${sim.steps} corrections.`;
  if (view.clusters) return <Joined sim={sim} size={high} c={c} />;
  return (
    <View accessible accessibilityRole="image" accessibilityLabel={`The model at work. ${told}`} style={{ width: wide, height: high, borderRadius: 10, backgroundColor: c.panel, overflow: 'hidden' }}>
      {view.tree ? <Grown view={view} part={part} wide={wide} high={high} c={c} /> : <Layers view={view} part={part} turn={turn} wide={wide} high={high} c={c} moving={seen && may && sim.slow !== false} />}
    </View>
  );
}

// How its main measure went, one bar for each mark so far. The newest stands at the right.
export function Course({ marks, measure, wide, high, c, step = 'correction' }) {
  const room = Math.floor(wide / 5), all = marks.filter((m) => Number.isFinite(m[measure.key])), shown = all.length > room ? all.filter((_, i) => i === all.length - 1 || i % Math.ceil(all.length / room) === 0) : all, now = all[all.length - 1], top = Math.max(0.05, ...all.map((m) => Math.min(1, measure.share(m[measure.key]))));
  return (
    <View accessible accessibilityLabel={`${measure.name}: ${measure.format(all[0][measure.key])} at the start, ${measure.format(now[measure.key])} now.`} style={{ width: wide, height: high }}>
      <Text numberOfLines={wide < 130 ? 3 : 2} style={{ color: c.soft, fontSize: 12, lineHeight: 15, fontWeight: '600' }}>{measure.name}</Text>
      <Text numberOfLines={1} style={{ color: c.ink, fontSize: 16, lineHeight: 20, fontWeight: '800' }}>{measure.format(now[measure.key])}</Text>
      <View style={{ flex: 1, flexDirection: 'row', alignItems: 'flex-end', gap: 1, borderBottomWidth: 2, borderColor: c.soft, marginTop: 3, overflow: 'hidden' }}>
        {shown.map((m, i) => <View key={i} style={{ width: 4, height: `${Math.max(3, 100 * Math.min(1, measure.share(m[measure.key]) / top))}%`, borderRadius: 1, backgroundColor: i === shown.length - 1 ? c.accent : c.best }} />)}
      </View>
      <Text numberOfLines={1} style={{ color: c.soft, fontSize: 11, lineHeight: 14 }}>{`${wide < 130 ? '' : `${step}s →  `}${measure.better === 'low' ? 'lower' : 'higher'} is better`}</Text>
    </View>
  );
}
