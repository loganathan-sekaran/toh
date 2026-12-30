// A graph with a frame, two named axes and lines, for the labs in which a graph is read. `lines` are
// { name, colour, points: [[x, y], ...], hidden, dashed }, `x` and
// `y` the axes { name, from, to }. `cursor` is an upright line at a place, `marks` are single points. `onTouch` is told the place that is touched.
import { useRef } from 'react';
import { PanResponder, Text, View } from 'react-native';

// whole numbers on a long scale, such as epochs, and two places on a short one
const plainFor = (axis) => (v) => String(axis.to - axis.from > 2 ? Math.round(v) : Math.round(v * 100) / 100);

function Segment({ a, b, colour, width, dashed }) {
  const long = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return <View style={{ position: 'absolute', left: (a[0] + b[0]) / 2 - long / 2 - 0.5, top: (a[1] + b[1]) / 2 - width / 2, width: long + 1, height: width, borderRadius: width / 2, backgroundColor: colour, opacity: dashed ? 0.45 : 1, transform: [{ rotate: `${Math.atan2(b[1] - a[1], b[0] - a[0])}rad` }] }} />;
}

export function Chart({ lines, x, y, width, height, c, title, cursor = null, marks = [], onTouch, label }) {
  const side = 40, wide = width - side - 8, px = (v) => ((v - x.from) / (x.to - x.from)) * wide, py = (v) => height - ((v - y.from) / (y.to - y.from)) * height;
  const latest = useRef(null);
  latest.current = (e) => onTouch && onTouch(Math.max(x.from, Math.min(x.to, x.from + (e.nativeEvent.locationX / wide) * (x.to - x.from))));
  const hands = useRef(PanResponder.create({ onStartShouldSetPanResponder: () => true, onMoveShouldSetPanResponder: () => true, onPanResponderTerminationRequest: () => false, onPanResponderGrant: (e) => latest.current(e), onPanResponderMove: (e) => latest.current(e) })).current;
  const nameX = plainFor(x), nameY = plainFor(y), middle = (axis) => (axis.from + axis.to) / 2;
  return (
    <View style={{ width, alignSelf: 'center' }}>
      {!!title && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '800', textAlign: 'center', marginBottom: 2 }}>{title}</Text>}
      <Text style={{ color: c.soft, fontSize: 13, fontWeight: '700', marginLeft: side }}>↑ {y.name}</Text>
      <View style={{ flexDirection: 'row' }}>
        <View style={{ width: side, height, justifyContent: 'space-between', alignItems: 'flex-end', paddingRight: 5 }}>
          {[y.to, middle(y), y.from].map((v, k) => <Text key={k} style={{ color: c.soft, fontSize: 12, lineHeight: 14 }}>{nameY(v)}</Text>)}
        </View>
        <View {...(onTouch ? hands.panHandlers : {})} accessible accessibilityRole="image" accessibilityLabel={label} style={{ width: wide, height, backgroundColor: c.panel, borderLeftWidth: 2, borderBottomWidth: 2, borderColor: c.ink, touchAction: 'none' }}>
          <View pointerEvents="none" style={{ position: 'absolute', left: 0, top: 0, right: 0, bottom: 0, overflow: 'hidden' }}>
            {[0.25, 0.5, 0.75].map((v) => <View key={v} style={{ position: 'absolute', left: 0, right: 0, top: v * height, height: 1, backgroundColor: c.line }} />)}
            {lines.filter((l) => !l.hidden).map((l) => l.points.slice(1).map((p, k) => <Segment key={`${l.name}${k}`} a={[px(l.points[k][0]), py(l.points[k][1])]} b={[px(p[0]), py(p[1])]} colour={l.colour} width={l.dashed ? 2 : 3.5} dashed={l.dashed} />))}
            {cursor !== null && <View style={{ position: 'absolute', left: px(cursor) - 1, top: 0, bottom: 0, width: 2, backgroundColor: c.ink }} />}
            {marks.map((m, k) => <View key={k} style={{ position: 'absolute', left: px(m.at[0]) - 7, top: py(m.at[1]) - 7, width: 14, height: 14, borderRadius: 7, backgroundColor: m.colour, borderWidth: 2.5, borderColor: c.ink }} />)}
          </View>
        </View>
      </View>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginLeft: side, width: wide }}>
        {[x.from, middle(x), x.to].map((v, k) => <Text key={k} style={{ color: c.soft, fontSize: 12 }}>{nameX(v)}</Text>)}
      </View>
      <Text style={{ color: c.soft, fontSize: 13, fontWeight: '700', textAlign: 'right', marginRight: 8 }}>{x.name} →</Text>
    </View>
  );
}
