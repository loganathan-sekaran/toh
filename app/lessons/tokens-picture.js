import { Text, View } from 'react-native';
import { GROUPS } from '../Plot';
import { TESTS } from '../core/tokens';
import { useKept } from '../useKept';
import { Field, Heading, styles } from '../ui';

// Text with every piece in a colour of its own, so the cuts can be seen.
function Cut({ words, c, size = 17 }) {
  let n = 0;
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 7, rowGap: 5 }}>
      {words.map((pieces, w) => (
        <View key={w} style={{ flexDirection: 'row' }}>
          {pieces.map((p, i) => {
            const colour = GROUPS[n++ % 5];
            return <View key={i} style={{ backgroundColor: `${colour}38`, borderBottomWidth: 3, borderColor: colour, paddingHorizontal: 2, marginRight: 1, borderRadius: 3 }}><Text style={{ color: c.ink, fontSize: size, fontWeight: '600' }}>{p.replace('_', '')}</Text></View>;
          })}
        </View>
      ))}
    </View>
  );
}

export function Stage({ sim, size, c }) {
  return <View style={{ minHeight: size, borderRadius: 10, backgroundColor: c.panel, padding: 14, justifyContent: 'center' }}><Cut words={sim.cut(TESTS[sim.settings.text])} c={c} /></View>;
}

export function Watch({ sim, c }) {
  if (!sim.merges.length) return null;
  return (
    <View style={{ marginTop: 14 }}>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Newest pieces</Text>
      <View style={[styles.notes, { marginTop: 8 }]}>{sim.merges.slice(-14).reverse().map(([a, b], i) => <View key={i} style={{ borderRadius: 8, backgroundColor: c.panel, paddingHorizontal: 10, paddingVertical: 6 }}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{a + b}</Text></View>)}</View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>A piece with _ can only stand at the start of a word.</Text>
    </View>
  );
}

export function Test({ sim, c }) {
  const [text, setText] = useKept('tokens.text', 'unbelievable strawberry farmer'), words = sim.cut(text), n = words.reduce((s, p) => s + p.length, 0);
  return (
    <View style={styles.block}>
      <Heading c={c}>Cut your own text</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{sim.steps ? `With the ${sim.steps} joins learned so far.` : 'No joins yet, so every letter stands alone.'}</Text>
      <Field c={c} label="Your text" value={text} onChange={setText} />
      <View style={{ marginTop: 14 }}><Cut words={words} c={c} size={19} /></View>
      <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 12 }}><Text style={{ fontWeight: '800' }}>{n} {n === 1 ? 'piece' : 'pieces'}</Text> for {words.length} {words.length === 1 ? 'word' : 'words'} and signs, or {words.reduce((s, p) => s + p.join('').replace('_', '').length, 0)} letters.</Text>
    </View>
  );
}
