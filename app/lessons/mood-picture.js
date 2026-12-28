import { Text, View } from 'react-native';
import { GROUPS } from '../Plot';
import { useKept } from '../useKept';
import { Button, Chances, Field, Heading, styles } from '../ui';

const HAPPY = GROUPS[1], SAD = GROUPS[0];

// A sentence whose words glow by their pull: orange towards happy, blue towards sad.
export function Weighed({ read, c, big }) {
  const pull = read.words.map((_, i) => read.parts.filter((p) => p.at.includes(i)).reduce((s, p) => s + p.weight / p.at.length, 0)), new_ = read.words.map((_, i) => read.parts.some((p) => p.at.length === 1 && p.at[0] === i && !p.known));
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'center', gap: 6 }}>
      {read.words.map((word, i) => (
        <View key={i} style={{ alignItems: 'center' }}>
          <View style={{ borderRadius: 8, overflow: 'hidden', backgroundColor: c.page, paddingHorizontal: 10, paddingVertical: big ? 9 : 6 }}>
            <View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: pull[i] > 0 ? HAPPY : SAD, opacity: Math.min(0.75, Math.abs(pull[i]) / 2.5) }} />
            <Text style={{ color: c.ink, fontSize: big ? 20 : 17, fontWeight: '700' }}>{word}</Text>
          </View>
          <Text style={{ color: c.soft, fontSize: 13 }}>{new_[i] ? 'unknown' : `${pull[i] >= 0 ? '+' : ''}${pull[i].toFixed(1)}`}</Text>
        </View>
      ))}
    </View>
  );
}

// The total on a scale from sad to happy.
function Scale({ p, c }) {
  return (
    <View style={{ alignSelf: 'stretch', marginTop: 14 }}>
      <View style={{ height: 12, borderRadius: 6, backgroundColor: c.page, flexDirection: 'row', overflow: 'hidden' }}>
        <View style={{ flex: 1, backgroundColor: SAD, opacity: 0.45 }} /><View style={{ flex: 1, backgroundColor: HAPPY, opacity: 0.45 }} />
      </View>
      <View style={{ position: 'absolute', top: -5, left: `${Math.max(2, Math.min(98, p * 100))}%`, marginLeft: -11, width: 22, height: 22, borderRadius: 11, backgroundColor: p > 0.5 ? HAPPY : SAD, borderWidth: 3, borderColor: c.ink }} />
      <View style={[styles.between, { marginTop: 8 }]}><Text style={{ color: c.soft, fontSize: 14 }}>sad</Text><Text style={{ color: c.soft, fontSize: 14 }}>happy</Text></View>
    </View>
  );
}

export function Stage({ sim, size, c }) {
  const read = sim.read(sim.unseen[sim.shown % sim.unseen.length].text);
  return <View style={{ minHeight: size * 0.8, borderRadius: 10, backgroundColor: c.panel, padding: 14, justifyContent: 'center' }}><Weighed read={read} c={c} big /><Scale p={read.p} c={c} /></View>;
}

export function Watch({ sim, c, show }) {
  const list = Object.entries(sim.weight).sort((a, b) => b[1] - a[1]), shown = [...list.slice(0, 6), ...list.slice(-6)], most = Math.max(0.01, ...list.map(([, w]) => Math.abs(w)));
  return (
    <View>
      <View style={styles.buttons}><Button c={c} title="Another sentence" onPress={() => { sim.shown++; show(); }} /></View>
      {list.length > 11 && (
        <View style={{ marginTop: 16 }}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>The heaviest weights</Text>
          {shown.map(([word, w]) => (
            <View key={word} style={{ flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 5 }}>
              <Text numberOfLines={1} style={{ width: 110, color: c.ink, fontSize: 15 }}>{word}</Text>
              <View style={{ flex: 1, height: 12 }}><View style={{ position: 'absolute', height: 12, borderRadius: 4, backgroundColor: w > 0 ? HAPPY : SAD, left: w > 0 ? '50%' : `${50 - 50 * -w / most}%`, width: `${Math.max(1, 50 * Math.abs(w) / most)}%` }} /></View>
              <Text style={{ width: 40, textAlign: 'right', color: c.soft, fontSize: 14 }}>{w.toFixed(1)}</Text>
            </View>
          ))}
        </View>
      )}
    </View>
  );
}

export function Test({ sim, c }) {
  const [text, setText] = useKept('mood.text', 'the party was not boring'), read = sim.read(text);
  return (
    <View style={styles.block}>
      <Heading c={c}>Write your own</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{sim.steps ? 'It knows words such as good, lovely, tasty, bad, boring and broken. See what it does with others.' : 'Train it first. No word has a weight yet.'}</Text>
      <Field c={c} label="Your sentence" value={text} onChange={setText} />
      {read.words.length > 0 && <View style={{ marginTop: 14 }}><Weighed read={read} c={c} /></View>}
      <Chances c={c} marked={read.p > 0.5 ? 'happy' : 'sad'} rows={[['happy', read.p, HAPPY], ['sad', 1 - read.p, SAD]]} />
      {read.words.length > 0 && read.parts.every((p) => !p.known) && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>It has met none of these words, so this is only its starting guess.</Text>}
    </View>
  );
}
