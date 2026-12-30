import { useMemo } from 'react';
import { Text, View } from 'react-native';
import { GROUPS, Plot, askEverywhere } from '../Plot';

export function Stage({ sim, size, c, bare }) {
  const map = useMemo(() => askEverywhere((x) => { const p = sim.judge(x) / 0.9; return { group: p > 0.5 ? 0 : 1, sure: Math.min(1, Math.abs(p - 0.5) * 2) }; }, 18), [sim, sim.steps]);
  return <Plot c={c} size={size} map={map} label="Real dots in blue, fakes in orange, over the opinion of the detective"
    dots={[...sim.real.map((x) => ({ x, group: 0, r: 3 })), ...sim.fakes().map((x, i) => ({ x: x.map((v) => Math.max(-1, Math.min(1, v))), group: 1, r: bare ? (i ? 2.5 : 8) : 4, ring: bare && !i ? c.ink : undefined }))]} />;
}

export function Watch({ c }) {
  return (
    <View style={{ flexDirection: 'row', gap: 18, marginTop: 6 }}>
      {[['real', 0], ['fake', 1]].map(([name, g]) => (
        <View key={name} style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
          <View style={{ width: 14, height: 14, borderRadius: 7, backgroundColor: GROUPS[g] }} />
          <Text style={{ color: c.ink, fontSize: 15 }}>{name}</Text>
        </View>
      ))}
    </View>
  );
}
