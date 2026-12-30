import { useMemo } from 'react';
import { Text, View } from 'react-native';
import { GROUPS, Plot, askEverywhere } from '../Plot';

export function Stage({ sim, size, c }) {
  const map = useMemo(() => askEverywhere((x) => { const p = sim.predict(x); return { group: p > 0.5 ? 1 : 0, sure: Math.abs(p - 0.5) * 2 }; }), [sim, sim.steps]);
  return <Plot c={c} size={size} map={map} label="Two groups of dots, over what the tree would answer in each place"
    dots={sim.train.map((e) => ({ x: e.x, group: e.label, ring: (sim.predict(e.x) > 0.5) === (e.label === 1) ? undefined : c.ink }))} />;
}

// The questions, each a step further in than the one it follows from.
export function Watch({ sim, c }) {
  const words = sim.words();
  return (
    <View>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 14 }}>{sim.settings.trees > 1 ? 'The questions of the first tree' : 'Its questions'}</Text>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginBottom: 6 }}>The middle of the picture is 0. Left and below are minus numbers.</Text>
      {words.map(({ deep, text, group }, i) => (
        <View key={i} style={{ flexDirection: 'row', alignItems: 'center', gap: 6, marginLeft: Math.min(deep, 7) * 14, paddingVertical: 3 }}>
          {group !== undefined && <View style={{ width: 12, height: 12, borderRadius: 6, backgroundColor: GROUPS[group] }} />}
          <Text style={{ color: c.ink, fontSize: 15, flexShrink: 1 }}>{text}</Text>
        </View>
      ))}
      {sim.steps * 2 + 1 > words.length && <Text style={{ color: c.soft, fontSize: 14 }}>and more</Text>}
    </View>
  );
}
