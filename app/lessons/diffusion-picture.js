import { useMemo } from 'react';
import { Text, View } from 'react-native';
import { GROUPS, Plot } from '../Plot';
import { Slider, styles } from '../ui';

const inside = (x) => x.map((v) => Math.max(-1, Math.min(1, v)));
const atTurn = (sim) => (sim.view === sim.settings.turns ? 'finished' : sim.view === 0 ? 'only noise' : `turn ${sim.view} of ${sim.settings.turns}`);

export function Stage({ sim, size, c }) {
  const list = useMemo(() => sim.way()[sim.view], [sim, sim.steps, sim.view]);
  return <Plot c={c} size={size} label={`Real dots in blue, new dots in orange: ${atTurn(sim)}`}
    dots={[...sim.real.map((x) => ({ x: inside(x), group: 0, r: 3 })), ...list.map((x) => ({ x: inside(x), group: 1, r: 4 }))]} />;
}

export function Watch({ sim, c, width, show }) {
  const { turns } = sim.settings, way = sim.way(), side = Math.min(200, width - 32);
  return (
    <View>
      <View style={{ flexDirection: 'row', gap: 18, marginTop: 6 }}>
        {[['real', 0], ['new', 1]].map(([name, g]) => (
          <View key={name} style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
            <View style={{ width: 14, height: 14, borderRadius: 7, backgroundColor: GROUPS[g] }} />
            <Text style={{ color: c.ink, fontSize: 15 }}>{name}</Text>
          </View>
        ))}
      </View>
      <View style={[styles.between, { marginTop: 12 }]}>
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>From noise to picture</Text>
        <Text style={{ color: c.ink, fontSize: 15 }}>{atTurn(sim)}</Text>
      </View>
      <Slider c={c} label="From noise to picture" text={atTurn(sim)} count={turns + 1} value={sim.view} onChange={(k) => { sim.view = k; show(); }} />
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 16 }}>The way of a few dots</Text>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginBottom: 8 }}>Each line begins in the noise. The large dot is where it ends.</Text>
      <Plot c={c} size={side} label="Lines from the noise to the finished place of eight dots"
        lines={[0, 1, 2, 3, 4, 5, 6, 7].flatMap((k) => way.slice(1).map((list, t) => ({ from: inside(way[t][k]), to: inside(list[k]), colour: GROUPS[k], width: 2 })))}
        dots={[0, 1, 2, 3, 4, 5, 6, 7].map((k) => ({ x: inside(way[turns][k]), group: k, r: 6 }))} />
    </View>
  );
}
