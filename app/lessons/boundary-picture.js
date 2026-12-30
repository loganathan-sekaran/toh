import { useMemo } from 'react';
import { Plot, askEverywhere } from '../Plot';

// `bare`: small, below the network. The dot that is followed there is the large one.
export function Stage({ sim, size, c, bare }) {
  const map = useMemo(() => askEverywhere((x) => { const p = sim.predict(x); return { group: p > 0.5 ? 1 : 0, sure: Math.abs(p - 0.5) * 2 }; }), [sim, sim.steps]);
  return <Plot c={c} size={size} map={map} label="Two groups of dots, over what the network would answer in each place"
    dots={sim.train.map((e, i) => ({ x: e.x, group: e.label, r: !bare ? undefined : i === sim.followed ? 8 : 3, ring: (sim.predict(e.x) > 0.5) === (e.label === 1) ? undefined : c.ink }))} />;
}
