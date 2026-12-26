// A square picture of dots, lines and coloured regions, drawn with plain views.
// Positions run from -1 to 1 in both directions, with 1 at the top.
import { memo } from 'react';
import { Text, View } from 'react-native';

// Colours for groups, clear of each other in light and dark, and for common colour blindness.
export const GROUPS = ['#2f7de1', '#ef8a2b', '#7a4fd0', '#12a594', '#e0518d', '#b8a100', '#64748b', '#c0392b'];
const at = (v, size) => (v + 1) / 2 * size;

// A map of what the model would answer everywhere. `regions` has `n` x `n` entries, top row
// first, each { group, sure } with sure from 0 to 1. Equal neighbours are drawn as one strip.
const Regions = memo(function Regions({ regions, n, size }) {
  const edge = (i) => Math.round(i * size / n), strips = []; // whole pixels, so strips meet without seams
  for (let i = 0; i < n; i++) {
    let from = 0;
    const key = (j) => { const r = regions[i * n + j]; return `${r.group}-${Math.round(r.sure * 5)}`; };
    for (let j = 1; j <= n; j++) {
      if (j < n && key(j) === key(from)) continue;
      const r = regions[i * n + from];
      strips.push(<View key={`${i}-${from}`} style={{ position: 'absolute', top: edge(i), left: edge(from), height: edge(i + 1) - edge(i), width: edge(j) - edge(from), backgroundColor: GROUPS[r.group], opacity: 0.06 + 0.4 * Math.round(r.sure * 5) / 5 }} />);
      from = j;
    }
  }
  return <>{strips}</>;
});

// Asks the model about every cell. `ask([x, y])` gives { group, sure }.
export function askEverywhere(ask, n = 22) {
  const out = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out.push(ask([(j + 0.5) / n * 2 - 1, 1 - (i + 0.5) / n * 2]));
  return { regions: out, n };
}

export function Line({ from, to, size, colour, width = 3, dashed }) {
  const x1 = at(from[0], size), y1 = size - at(from[1], size), x2 = at(to[0], size), y2 = size - at(to[1], size);
  const long = Math.hypot(x2 - x1, y2 - y1);
  return (
    <View style={{ position: 'absolute', left: (x1 + x2) / 2 - long / 2, top: (y1 + y2) / 2 - width / 2, width: long, height: dashed ? 0 : width, borderTopWidth: dashed ? width : 0, borderStyle: 'dashed',
      borderColor: colour, backgroundColor: dashed ? undefined : colour, transform: [{ rotate: `${Math.atan2(y2 - y1, x2 - x1)}rad` }] }} />
  );
}

// `dots`: { x: [x, y], group or colour, r, ring (an outline colour), hollow, label }
export function Plot({ size, map, lines = [], dots = [], c, x, y, onPress, label }) {
  return (
    <View style={{ alignSelf: 'center' }} accessible={!!label} accessibilityRole={label ? 'image' : undefined} accessibilityLabel={label}>
      <View style={{ width: size, height: size, borderRadius: 10, overflow: 'hidden', backgroundColor: c.panel }}
        onStartShouldSetResponder={() => !!onPress} onResponderRelease={(e) => onPress && onPress([e.nativeEvent.locationX / size * 2 - 1, 1 - e.nativeEvent.locationY / size * 2])}>
        <View pointerEvents="none" style={{ width: size, height: size }}>
          {map && <Regions {...map} size={size} />}
          {lines.map((line, i) => <Line key={i} {...line} size={size} />)}
          {dots.map((d, i) => {
            const r = d.r || 4.5, colour = d.colour || GROUPS[d.group];
            return (
              <View key={i} style={{ position: 'absolute', left: at(d.x[0], size) - r, top: size - at(d.x[1], size) - r, width: 2 * r, height: 2 * r, borderRadius: d.square ? 3 : r,
                backgroundColor: d.hollow ? 'transparent' : colour, borderWidth: d.ring || d.hollow ? 2 : 0.8, borderColor: d.ring || (d.hollow ? colour : c.page), alignItems: 'center', justifyContent: 'center' }}>
                {d.label ? <Text numberOfLines={1} style={{ color: '#ffffff', fontSize: Math.min(13, r * 1.2), fontWeight: '800' }}>{d.label}</Text> : null}
              </View>
            );
          })}
        </View>
      </View>
      {x && <Text style={{ color: c.soft, fontSize: 13, textAlign: 'center', marginTop: 2 }}>{x} →{y ? `   ↑ ${y}` : ''}</Text>}
    </View>
  );
}

// A small grey picture, 8 by 8 unless told otherwise. Values run from 0 (paper) to 1 (ink).
export const Pixels = memo(function Pixels({ values, size, side = 8, label }) {
  const edge = (i) => Math.round(i * size / side), rows = [];
  for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) {
    const v = Math.max(0, Math.min(1, values[i * side + j]));
    if (v > 0.04) rows.push(<View key={i * side + j} style={{ position: 'absolute', top: edge(i), left: edge(j), width: edge(j + 1) - edge(j), height: edge(i + 1) - edge(i), backgroundColor: '#12282c', opacity: Math.round(v * 20) / 20 }} />);
  }
  return <View accessible={!!label} accessibilityRole={label ? 'image' : undefined} accessibilityLabel={label} style={{ width: size, height: size, backgroundColor: '#ffffff', borderRadius: 4, overflow: 'hidden' }}>{rows}</View>;
});
