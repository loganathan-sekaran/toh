import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { INVENTED } from '../core/nextword';
import { Button, Chances, Heading, Slider, styles } from '../ui';

const name = (w) => (w === '.' ? '(end)' : w);
const likeliest = (sim, list, heat, n) => { const p = sim.next(list, heat); return [...p].map((share, i) => [name(sim.vocab[i]), share]).sort((a, b) => b[1] - a[1]).slice(0, n); };

export function Stage({ sim, size, c }) {
  const e = sim.example, seen = sim.settings.context, rows = likeliest(sim, e.start, 1, 5);
  return (
    <View style={{ minHeight: size, borderRadius: 10, backgroundColor: c.panel, padding: 12, justifyContent: 'center' }}>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 5 }}>
        {(e.start.length ? e.start : ['(start)']).map((w, i, all) => { const on = i >= all.length - seen; return <View key={i} style={{ backgroundColor: on ? c.board : c.page, borderRadius: 7, paddingHorizontal: 8, paddingVertical: 5 }}><Text style={{ color: on ? c.onBoard : c.soft, fontSize: 16, fontWeight: '700' }}>{w}</Text></View>; })}
        <View style={{ borderWidth: 2, borderColor: c.accent, borderRadius: 7, paddingHorizontal: 9, paddingVertical: 3 }}><Text style={{ color: c.accent, fontSize: 16, fontWeight: '800' }}>?</Text></View>
      </View>
      <Chances c={{ ...c, panel: c.page }} marked={name(e.word)} rows={rows} />
    </View>
  );
}

const STARTS = ['the capital of france is', 'the capital of', 'the cow', INVENTED[0]];
export function Test({ sim, c }) {
  const [start, setStart] = useState(STARTS[0]), [heat, setHeat] = useState(5), [made, setMade] = useState([]);
  const t = heat / 5, list = start.split(' ');
  const pick = (s) => { setStart(s); setMade([]); };
  return (
    <View style={styles.block}>
      <Heading c={c}>Let it write</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{sim.steps ? 'Choose a beginning. The last one is a trap.' : 'Train it first, or it only guesses.'}</Text>
      <View accessibilityRole="radiogroup" style={{ gap: 6, marginTop: 8 }}>
        {STARTS.map((s) => (
          <Pressable key={s} onPress={() => pick(s)} role="radio" aria-checked={s === start} style={{ minHeight: 44, borderRadius: 10, borderWidth: 2, borderColor: s === start ? c.accent : c.line, justifyContent: 'center', paddingHorizontal: 12 }}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: s === start ? '800' : '500' }}>{s} ...</Text>
          </Pressable>
        ))}
      </View>
      <View style={[styles.between, { marginTop: 14 }]}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Temperature</Text><Text style={{ color: c.ink, fontSize: 16 }}>{t.toFixed(1)}, {t < 0.1 ? 'always the likeliest' : t < 0.7 ? 'careful' : t <= 1.1 ? 'as learned' : t < 1.7 ? 'daring' : 'wild'}</Text></View>
      <Slider c={c} label="Temperature" text={t.toFixed(1)} count={13} value={heat} onChange={setHeat} />
      <Text style={{ color: c.soft, fontSize: 14 }}>Chances for the next word at this temperature:</Text>
      <Chances c={c} rows={likeliest(sim, list, t, 4)} />
      <View style={styles.buttons}><Button c={c} main title="Write 4 times" onPress={() => setMade([0, 1, 2, 3].map(() => sim.write(list, t).join(' ')))} /></View>
      {made.map((s, i) => <Text key={i} style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 8 }}><Text style={{ color: c.soft }}>{start}</Text><Text style={{ fontWeight: '800' }}>{s.slice(start.length)}</Text></Text>)}
    </View>
  );
}
