import { useMemo } from 'react';
import { Text, View } from 'react-native';
import { GROUPS, Plot, askEverywhere } from '../Plot';
import { Confusion } from '../Scores';
import { HIGH, INPUTS, KINDS, LOW, MEASURES } from '../core/flowers';
import { highest } from '../core/nn';
import { useKept } from '../useKept';
import { Heading, Slider, percent, styles } from '../ui';

const place = (cm, i) => (2 * (cm - LOW[i]) / (HIGH[i] - LOW[i]) - 1) * 0.92;

export function Stage({ sim, size, c, bare }) {
  const [a, b] = sim.settings.inputs === 'sepals' ? [0, 1] : [2, 3], two = INPUTS[sim.settings.inputs].use.length === 2;
  const map = useMemo(() => (two ? askEverywhere(([x, y]) => { const p = sim.predict([x / 0.92, y / 0.92]), k = highest(p); return { group: [0, 1, 2][k], sure: Math.max(0, (p[k] - 1 / 3) * 1.5) }; }) : null), [sim, sim.steps]);
  const wrong = (e) => sim.steps > 0 && highest(sim.predict(e.x)) !== e.label;
  return <Plot c={c} size={size} map={map} {...(bare ? {} : { x: MEASURES[a], y: MEASURES[b] })} label={`Flowers by ${MEASURES[a]} and ${MEASURES[b]}`}
    dots={[...sim.train, ...sim.unseen].map((e, i) => ({ x: [place(e.cm[a], a), place(e.cm[b], b)], group: e.label, r: !bare ? undefined : i === sim.followed ? 8 : 3, ring: wrong(e) ? c.ink : undefined }))} />;
}

export function Scores({ sim, c, width }) {
  return (
    <View style={{ marginTop: 16 }}>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Which kinds it mixes up, on new flowers</Text>
      <Confusion table={sim.confusion()} names={KINDS} c={c} width={width} />
    </View>
  );
}

// Make up a flower with the sliders and see what the model calls it.
export function Test({ sim, c }) {
  const [cm, setCm] = useKept('flowers.cm', [5.8, 3.0, 4.4, 1.4]), p = sim.fromCm(cm), used = INPUTS[sim.settings.inputs].use;
  return (
    <View style={styles.block}>
      <Heading c={c}>Make up a flower</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{sim.steps ? 'Move a measurement and watch the chances.' : 'The model is not trained yet, so its answers mean nothing. Train it first.'}</Text>
      {KINDS.map((kind, k) => (
        <View key={kind} style={{ marginTop: 8 }}>
          <View style={styles.between}>
            <Text style={{ color: c.ink, fontSize: 15, fontWeight: k === highest(p) ? '800' : '400' }}>{kind}</Text>
            <Text style={{ color: c.ink, fontSize: 15 }}>{percent(p[k])}</Text>
          </View>
          <View style={{ height: 10, borderRadius: 5, backgroundColor: c.panel }}><View style={{ height: 10, borderRadius: 5, backgroundColor: GROUPS[k], width: `${Math.max(1, p[k] * 100)}%` }} /></View>
        </View>
      ))}
      {used.map((i) => {
        const steps = Math.round((HIGH[i] - LOW[i]) * 10);
        return (
          <View key={i} style={{ marginTop: 14 }}>
            <View style={styles.between}>
              <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>{MEASURES[i]}</Text>
              <Text style={{ color: c.ink, fontSize: 15 }}>{cm[i].toFixed(1)} cm</Text>
            </View>
            <Slider c={c} label={MEASURES[i]} text={`${cm[i].toFixed(1)} cm`} count={steps + 1} value={Math.round((cm[i] - LOW[i]) * 10)} onChange={(v) => setCm((old) => old.map((o, j) => (j === i ? LOW[i] + v / 10 : o)))} />
          </View>
        );
      })}
    </View>
  );
}
