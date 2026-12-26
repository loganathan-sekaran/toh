import { Text, View } from 'react-native';
import { NAMES } from '../core/attention';
import { Button, styles } from '../ui';

export function Stage({ sim, size, c, width }) {
  const e = sim.tests[(sim.shown || 0) % sim.tests.length], lookup = sim.settings.task === 'lookup';
  // On the look-up task, one row for each person who could be asked about.
  const rows = lookup ? e.keys.map((who, i) => ({ ask: who, want: e.digits[i] })) : e.asks.map((ask, t) => ({ ask, want: e.wants[t] }));
  const side = 74, answer = 52, cw = Math.floor((Math.min(width - 32, 460) - side - answer) / e.keys.length), ch = Math.min(40, Math.floor((size - 44) / rows.length));
  const text = { color: c.ink, fontSize: 14, textAlign: 'center' };
  return (
    <View style={{ height: size, justifyContent: 'center', alignItems: 'center' }} accessible accessibilityRole="image" accessibilityLabel="A table of where it looks for each answer">
      <View style={{ flexDirection: 'row' }}>
        <View style={{ width: side }} />
        {e.keys.map((key, i) => <View key={i} style={{ width: cw, height: 38 }}>{lookup && <Text style={[text, { fontSize: 13, color: c.soft }]}>{NAMES[key]}</Text>}<Text style={[text, { fontWeight: '800', fontSize: 17 }]}>{e.digits[i] + 1}</Text></View>)}
        <Text style={[text, { width: answer, color: c.soft, fontSize: 13 }]}>it says</Text>
      </View>
      {rows.map(({ ask, want }, t) => {
        const { a, p } = sim.look(e, ask), says = p.indexOf(Math.max(...p)), target = lookup ? t : sim.settings.task === 'copy' ? t : e.keys.length - 1 - t;
        return (
          <View key={t} style={{ flexDirection: 'row', alignItems: 'center', height: ch }}>
            <Text style={[text, { width: side, textAlign: 'left', fontWeight: '700', fontSize: 13 }]}>{lookup ? `${NAMES[ask]} has?` : `answer ${t + 1}`}</Text>
            {a.map((share, i) => (
              <View key={i} style={{ width: cw - 3, height: ch - 3, margin: 1.5, borderRadius: 5, overflow: 'hidden', backgroundColor: c.panel, borderWidth: i === target ? 2 : 0, borderColor: c.ink, alignItems: 'center', justifyContent: 'center' }}>
                <View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: '#ef8a2b', opacity: share * 0.9 }} />
                {ch > 22 && <Text style={{ color: c.ink, fontSize: 13 }}>{Math.round(share * 100)}</Text>}
              </View>
            ))}
            <Text style={[text, { width: answer, fontWeight: '800', color: says === want ? c.best : c.circles }]}>{says + 1} {says === want ? '✓' : '✕'}</Text>
          </View>
        );
      })}
    </View>
  );
}

export function Watch({ sim, c, show }) {
  return <View style={styles.buttons}><Button c={c} title="Another row" onPress={() => { sim.shown = (sim.shown || 0) + 1; show(); }} /></View>;
}
