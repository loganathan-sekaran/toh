import { Plot } from '../Plot';

// Sizes 0.3 to 2.7 and prices 0 to 5 are spread over the square.
const X = (x) => (x - 1.5) / 1.2, Y = (y) => (y - 2.4) / 2.4;

export function Stage({ sim, size, c }) {
  const n = sim.settings.model === 'nearest' ? 60 : 1, lines = [];
  const line = (a, b) => ({ from: [X(a), Y(sim.predict(a))], to: [X(b), Y(sim.predict(b))], colour: c.accent });
  if (!sim.broken) {
    for (const e of sim.train) {
      const p = sim.predict(e.x);
      if (Math.abs(p - e.y) > 0.02) lines.push({ from: [X(e.x), Y(e.y)], to: [X(e.x), Y(p)], colour: c.circles, width: 1 });
    }
    for (let i = 0; i < n; i++) lines.push(line(0.3 + 2.4 * i / n, 0.3 + 2.4 * (i + 1) / n));
  }
  return <Plot c={c} size={size} lines={lines} dots={sim.train.map((e) => ({ x: [X(e.x), Y(e.y)], group: 1 }))} x="size" y="price"
    label={sim.broken ? 'Houses by size and price. The line has flown off the picture.' : 'Houses by size and price, with the line the model draws'} />;
}
