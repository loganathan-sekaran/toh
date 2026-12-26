import { Text, View } from 'react-native';
import { GROUPS } from '../Plot';
import { N } from '../core/maze';

const ARROWS = ['↑', '→', '↓', '←'];

export function Stage({ sim, size, c }) {
  const cell = Math.floor(size / N), walked = new Set(sim.steps ? sim.path.map((p) => p.join()) : []);
  const top = Math.max(0.05, ...sim.q.map((q) => Math.max(...q))), at = sim.steps ? sim.path[sim.path.length - 1] : sim.start;
  return (
    <View accessible accessibilityRole="image" accessibilityLabel={`The maze with what it has learned after ${sim.steps} attempts`} style={{ alignSelf: 'center', borderRadius: 10, overflow: 'hidden', backgroundColor: c.panel }}>
      {sim.map.map((row, i) => (
        <View key={i} style={{ flexDirection: 'row' }}>
          {row.map((what, j) => {
            const q = sim.q[i * N + j], v = Math.max(...q), known = q.some((x) => x !== 0), here = at[0] === i && at[1] === j;
            const shade = v >= 0 ? v / top : Math.min(1, -v / 0.3);
            return (
              <View key={j} style={{ width: cell, height: cell, borderWidth: 0.5, borderColor: c.page, alignItems: 'center', justifyContent: 'center', backgroundColor: what === '#' ? c.board : what === 'P' ? c.circles : undefined }}>
                {known && what !== '#' && what !== 'P' && <View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: v >= 0 ? c.best : c.circles, opacity: 0.08 + 0.72 * shade }} />}
                {what === 'G' ? <Text style={{ color: c.ink, fontSize: cell * 0.3, fontWeight: '800' }}>goal</Text>
                  : what === 'P' ? <Text style={{ color: '#ffffff', fontSize: cell * 0.34, fontWeight: '800' }}>pit</Text>
                    : known ? <Text style={{ color: c.ink, fontSize: cell * 0.5, lineHeight: cell * 0.62, fontWeight: '700' }}>{ARROWS[q.indexOf(v)]}</Text> : null}
                {walked.has(`${i},${j}`) && !here && <View style={{ position: 'absolute', right: 3, top: 3, width: cell * 0.2, height: cell * 0.2, borderRadius: cell * 0.1, backgroundColor: GROUPS[1] }} />}
                {here && <View style={{ position: 'absolute', width: cell * 0.6, height: cell * 0.6, borderRadius: cell * 0.3, backgroundColor: GROUPS[1], borderWidth: 2, borderColor: c.page }} />}
              </View>
            );
          })}
        </View>
      ))}
    </View>
  );
}

// How long each attempt took: tall at first, short once it knows the way.
export function Watch({ sim, c }) {
  const shown = sim.lengths.slice(-60), most = Math.max(...shown.map((n) => n || 0), 1);
  if (!sim.steps) return null;
  return (
    <View style={{ marginTop: 12 }}>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Moves in each attempt</Text>
      <View style={{ flexDirection: 'row', alignItems: 'flex-end', height: 60, gap: 1, marginTop: 6, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
        {shown.map((n, i) => <View key={i} style={{ flex: 1, maxWidth: 10, height: n === null ? 60 : Math.max(3, 60 * n / most), backgroundColor: n === null ? c.circles : c.accent }} />)}
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 4 }}>The last {shown.length}. Red ones never reached the goal. The shortest safe route has {sim.shortest} moves.</Text>
    </View>
  );
}
