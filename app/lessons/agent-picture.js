import { Text, View } from 'react-native';
import { GROUPS } from '../Plot';
import { TASKS } from '../core/agent';

export function Stage({ sim, size, c }) {
  const shown = sim.trail.slice(-3), first = sim.trail.length - shown.length;
  return (
    <View style={{ minHeight: size, borderRadius: 10, backgroundColor: c.panel, padding: 12 }}>
      <Text style={{ color: c.soft, fontSize: 13, fontWeight: '700' }}>Goal {sim.k + 1} of {TASKS.length}</Text>
      <Text style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{sim.task.goal}</Text>
      <View style={{ flex: 1, justifyContent: 'center', paddingVertical: 6, gap: 5 }}>
        {shown.length === 0 && <Text style={{ color: c.soft, fontSize: 15 }}>No turn taken yet.</Text>}
        {shown.map((t, i) => {
          const last = i === shown.length - 1;
          return (
            <View key={first + i} style={{ borderRadius: 8, backgroundColor: c.page, paddingHorizontal: 9, paddingVertical: 6, opacity: last ? 1 : 0.65 }}>
              <Text style={{ color: c.soft, fontSize: 13, lineHeight: 17 }}>{first + i + 1}. {t.think}</Text>
              <Text style={{ color: c.ink, fontSize: 14, lineHeight: 19 }}><Text style={{ fontWeight: '800', color: GROUPS[0] }}>{t.act}</Text>  →  <Text style={{ fontWeight: '800' }}>{t.look}</Text></Text>
            </View>
          );
        })}
      </View>
      <View style={{ flexDirection: 'row', gap: 6, alignItems: 'center', flexWrap: 'wrap', minHeight: 30 }}>
        <Text style={{ color: c.soft, fontSize: 13 }}>In mind:</Text>
        {sim.memory.length === 0 && <Text style={{ color: c.soft, fontSize: 13 }}>nothing</Text>}
        {sim.memory.map((m) => <View key={m.thing} style={{ borderRadius: 8, backgroundColor: m.sure ? c.best : c.long, paddingHorizontal: 8, paddingVertical: 3 }}><Text style={{ color: '#ffffff', fontSize: 13, fontWeight: '800' }}>{m.thing} {m.value}</Text></View>)}
      </View>
    </View>
  );
}

export function Watch({ sim, c }) {
  return (
    <View style={{ marginTop: 10 }}>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Its goals so far</Text>
      {TASKS.map((t, i) => {
        const d = sim.done[i];
        return <Text key={i} style={{ color: d ? (d.right ? c.best : c.circles) : c.soft, fontSize: 15, lineHeight: 22, marginTop: 4 }}>{d ? (d.right ? '✓' : '✕') : '·'} {t.goal}{d ? ` ${d.stopped ? 'Stopped' : d.right ? 'Right' : 'Wrong'}, ${d.moves} turns.` : ''}</Text>;
      })}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>In mind, green means looked up or calculated, and yellow means guessed.</Text>
    </View>
  );
}
