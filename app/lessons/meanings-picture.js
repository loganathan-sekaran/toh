import { TRY } from '../core/pageWords';
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { NAMED } from '../core/meanings';
import { GROUPS } from '../Plot';
import { Chances, Heading, styles } from '../ui';

const tint = (colour) => GROUPS[colour];

export function Stage({ sim, size, c, width }) {
  const wide = Math.min(width - 32, size * 1.35), at = NAMED.map((n) => { const p = sim.at(n.word); return { ...n, x: p[0], y: p[1] === undefined ? 0 : p[1] }; });
  const far = Math.max(0.5, ...at.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y)))) * 1.12, now = sim.sentence[sim.centre];
  // Labels that would cover each other are nudged apart up and down.
  const spots = at.map((p) => ({ ...p, left: (p.x / far + 1) / 2 * (wide - 56) - 2, top: (1 - p.y / far) / 2 * (size - 22) }));
  for (let round = 0; round < 30; round++) for (let i = 0; i < spots.length; i++) for (let j = 0; j < i; j++) {
    const a = spots[i], b = spots[j], over = 21 - Math.abs(a.top - b.top);
    if (over <= 0 || Math.abs(a.left - b.left) > 52) continue;
    const push = (a.top >= b.top ? 1 : -1) * over / 2;
    a.top = Math.max(0, Math.min(size - 22, a.top + push)); b.top = Math.max(0, Math.min(size - 22, b.top - push));
  }
  // the lines through the middle
  const axis = { position: 'absolute', backgroundColor: c.line };
  return (
    <View style={{ width: wide, height: size, alignSelf: 'center', borderRadius: 10, backgroundColor: c.panel, overflow: 'hidden' }} accessible accessibilityRole="image" accessibilityLabel="A map of words. Words used in similar sentences stand together.">
      <View style={{ ...axis, left: 0, right: 0, top: size / 2, height: 1 }} /><View style={{ ...axis, top: 0, bottom: 0, left: wide / 2, width: 1 }} />
      {spots.map((p) => (
        <View key={p.word} style={{ position: 'absolute', width: 60, alignItems: 'center', left: p.left, top: p.top }}>
          <View style={{ backgroundColor: tint(p.colour), borderRadius: 8, paddingHorizontal: 6, paddingVertical: 1, borderWidth: 2, borderColor: p.word === now && sim.steps ? c.ink : tint(p.colour) }}>
            <Text style={{ color: '#ffffff', fontSize: 13, fontWeight: '800' }}>{p.word}</Text>
          </View>
        </View>
      ))}
    </View>
  );
}

export function Watch({ sim, c }) {
  return sim.D === 2 ? null : <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>{sim.D === 1 ? 'With one number the words can only stand on a line.' : `Each word has ${sim.D} numbers. The map shows only the first two, so words that look close may be far apart in the others.`}</Text>;
}

export function Test({ sim, c }) {
  const [word, setWord] = useState('cat'), near = sim.nearest(word, 5);
  return (
    <View style={styles.block}>
      <Heading c={c}>{TRY.meanings(sim.steps).title}</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{TRY.meanings(sim.steps).about}</Text>
      <View style={styles.notes}>
        {NAMED.map((n) => (
          <Pressable key={n.word} onPress={() => setWord(n.word)} role="radio" aria-checked={n.word === word}
            style={{ minHeight: 44, minWidth: 64, paddingHorizontal: 10, borderRadius: 10, alignItems: 'center', justifyContent: 'center', borderWidth: 2, borderColor: n.word === word ? c.accent : c.panel, backgroundColor: c.panel }}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: n.word === word ? '800' : '500' }}>{n.word}</Text>
          </Pressable>
        ))}
      </View>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 16 }}>Most like "{word}"</Text>
      <Chances c={c} rows={near.map((n) => [n.word, Math.max(0, n.alike), tint(n.colour)])} />
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>100% means exactly the same direction from the middle. The colours show the true kind.</Text>
    </View>
  );
}
