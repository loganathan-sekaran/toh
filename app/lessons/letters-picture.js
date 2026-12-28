import { useState } from 'react';
import { Text, View } from 'react-native';
import { LETTERS } from '../core/letters';
import { useKept } from '../useKept';
import { Button, Chances, Field, Heading, styles } from '../ui';

const name = (i) => (i === 0 ? 'end' : LETTERS[i]);
const top = (p, n) => p.map((share, i) => ({ i, share })).sort((a, b) => b.share - a.share).slice(0, n);

// One training word with, after each letter, what the model expected to come next.
export function Stage({ sim, size, c, width }) {
  const word = sim.example.slice(0, 9), seen = sim.read(`.${sim.example}`), full = Math.min(width - 32, 420), col = full / (word.length + 1);
  return (
    <View style={{ height: size, width: full, alignSelf: 'center', borderRadius: 10, backgroundColor: c.panel, justifyContent: 'center', flexDirection: 'row', alignItems: 'center' }}
      accessible accessibilityRole="image" accessibilityLabel={`The word ${sim.example}, with the letters the model expected at each place`}>
      {['start', ...word].map((ch, t) => {
        const want = t < sim.example.length ? LETTERS.indexOf(sim.example[t]) : 0;
        return (
          <View key={t} style={{ width: col, alignItems: 'center', gap: 4 }}>
            <View style={{ width: col - 4, height: Math.min(46, col + 8), borderRadius: 8, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
              <Text style={{ color: c.onBoard, fontSize: t ? 22 : 11, fontWeight: '800' }}>{ch}</Text>
            </View>
            {top(seen[t].p, 3).map(({ i, share }) => (
              <View key={i} style={{ width: col - 4, height: 30, borderRadius: 6, overflow: 'hidden', backgroundColor: c.page, alignItems: 'center', justifyContent: 'center' }}>
                <View style={{ position: 'absolute', left: 0, right: 0, bottom: 0, height: `${Math.max(4, share * 100)}%`, backgroundColor: i === want ? c.best : c.long, opacity: 0.75 }} />
                <Text style={{ color: c.ink, fontSize: i ? 15 : 11, fontWeight: i === want ? '800' : '500' }}>{name(i)}</Text>
              </View>
            ))}
          </View>
        );
      })}
    </View>
  );
}

export function Test({ sim, c }) {
  const [start, setStart] = useKept('letters.start', 'wh'), [made, setMade] = useState([]);
  const text = start.toLowerCase().replace(/[^a-z]/g, '').slice(0, 12), seen = sim.read(`.${text}`), { p } = seen[seen.length - 1];
  const invent = () => setMade(Array.from({ length: 8 }, () => sim.invent(Math.random, text)));
  return (
    <View style={styles.block}>
      <Heading c={c}>You start, it goes on</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{sim.steps ? 'Type the beginning of a word. These are the letters it expects next.' : 'Train it first, or it only guesses.'}</Text>
      <Field c={c} label="The beginning of a word" value={start} onChange={setStart} max={12} />
      <Chances c={c} rows={top(p, 5).map(({ i, share }) => [i ? LETTERS[i] : 'the end', share])} />
      <View style={styles.buttons}><Button c={c} main title={text ? `Finish "${text}" 8 times` : 'Make up 8 words'} onPress={invent} /></View>
      <View style={styles.notes}>
        {made.map((word, i) => {
          const from = sim.train.includes(word) ? 'from its list' : sim.unseen.includes(word) ? 'real, never shown' : 'made up';
          return <View key={i} style={[styles.note, { backgroundColor: c.panel }]}><Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{word}</Text><Text style={{ color: c.soft, fontSize: 13 }}>{from}</Text></View>;
        })}
      </View>
    </View>
  );
}
