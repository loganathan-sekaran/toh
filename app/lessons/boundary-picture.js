import { useMemo } from 'react';
import { Plot, askEverywhere } from '../Plot';

export function Stage({ sim, size, c }) {
  const map = useMemo(() => askEverywhere((x) => { const p = sim.predict(x); return { group: p > 0.5 ? 1 : 0, sure: Math.abs(p - 0.5) * 2 }; }), [sim, sim.steps]);
  return <Plot c={c} size={size} map={map} label="Two groups of dots, over what the network would answer in each place"
    dots={sim.train.map((e) => ({ x: e.x, group: e.label, ring: (sim.predict(e.x) > 0.5) === (e.label === 1) ? undefined : c.ink }))} />;
}
