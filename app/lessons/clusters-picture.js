import { useMemo } from 'react';
import { Text, View } from 'react-native';
import { Plot } from '../Plot';
import { Clusters } from '../core/clusters';

export function Stage({ sim, size, c }) {
  return <Plot c={c} size={size} x="visits" y="spending" label="Dots coloured by the group they belong to, with a mark at the centre of each group"
    dots={[...sim.points.map((p, i) => ({ x: p.x, group: sim.belongs[i] < 0 ? 6 : sim.belongs[i], r: 4 })),
      ...sim.centres.map((x, k) => ({ x, group: k, r: 11, square: true, ring: c.ink, label: String(k + 1) }))]} />;
}

// The same dots grouped with every number of centres, starting far apart.
export function Scores({ sim, settings, c }) {
  const elbow = useMemo(() => [1, 2, 3, 4, 5, 6, 7, 8].map((k) => {
    const other = new Clusters({ ...settings, start: 'spread', k });
    other.points = sim.points; other.centres = other.begin(k, 'spread', () => 0); other.belongs = other.points.map(() => -1);
    while (!other.finished && other.steps < 100) other.step();
    return other.scores().distance;
  }), [sim]);
  return (
    <View style={{ marginTop: 18 }}>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>The elbow</Text>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>Average distance for each number of groups on these dots. Look for where the bars stop shrinking fast.</Text>
      <View style={{ flexDirection: 'row', alignItems: 'flex-end', gap: 6, marginTop: 8 }}>
        {elbow.map((d, i) => (
          <View key={i} style={{ flex: 1, alignItems: 'center' }}>
            <Text style={{ color: c.soft, fontSize: 13 }}>{d.toFixed(2)}</Text>
            <View style={{ alignSelf: 'stretch', height: Math.max(3, 90 * d / elbow[0]), borderRadius: 4, backgroundColor: i + 1 === settings.k ? c.best : c.accent }} />
            <Text style={{ color: c.ink, fontSize: 14, fontWeight: i + 1 === settings.k ? '800' : '400' }}>{i + 1}</Text>
          </View>
        ))}
      </View>
    </View>
  );
}
