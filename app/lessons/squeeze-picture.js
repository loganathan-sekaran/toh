import { useState } from 'react';
import { Text, View } from 'react-native';
import { GROUPS, Pixels, Plot } from '../Plot';
import { Button, Heading, Slider, styles } from '../ui';

// The numbers in the middle, each a bar to the left or right of zero.
function Code({ code, c, height }) {
  const bar = Math.min(16, Math.floor(height / code.length) - 2);
  return (
    <View style={{ width: 64, height, justifyContent: 'center', gap: 2 }}>
      {[...code].map((v, i) => (
        <View key={i} style={{ height: bar, borderRadius: 3, backgroundColor: c.panel, overflow: 'hidden' }}>
          <View style={{ position: 'absolute', height: bar, backgroundColor: v < 0 ? GROUPS[0] : GROUPS[1], left: v < 0 ? `${50 + v * 50}%` : '50%', width: `${Math.max(2, Math.abs(v) * 50)}%` }} />
        </View>
      ))}
    </View>
  );
}

export function Stage({ sim, size, c, width }) {
  const e = sim.unseen[sim.shown], { code, picture } = sim.rebuild(e.x), s = Math.round(Math.min(size * 0.72, (width - 32 - 68 - 48) / 2));
  const under = { color: c.soft, fontSize: 13, textAlign: 'center', marginTop: 3 };
  return (
    <View style={{ height: size, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 12, borderRadius: 10, backgroundColor: c.panel }}>
      <View><Pixels values={e.x} size={s} label={`The original, a ${e.label}`} /><Text style={under}>original</Text></View>
      <View style={{ backgroundColor: c.page, borderRadius: 6, padding: 2 }}><Code code={code} c={c} height={Math.round(s * 0.7)} /></View>
      <View><Pixels values={picture} size={s} label="The copy" /><Text style={under}>copy</Text></View>
    </View>
  );
}

export function Watch({ sim, c, width, show }) {
  const next = () => { sim.shown = (sim.shown + 7) % sim.unseen.length; show(); };
  return (
    <View>
      <View style={styles.buttons}><Button c={c} title="Another picture" onPress={next} /></View>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 16 }}>The map</Text>
      {sim.code === 2 ? (
        <>
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginBottom: 8 }}>Every new picture, placed by its two numbers. The labels are only for you: the network never sees them.</Text>
          <Plot c={c} size={Math.min(300, width - 32)} x="first number" y="second number" label="Pictures placed by their two numbers"
            dots={sim.unseen.map((e, i) => { const { code } = sim.rebuild(e.x); return { x: [code[0] * 0.92, code[1] * 0.92], group: e.label % 8, r: 8, label: String(e.label), ring: i === sim.shown ? c.ink : undefined }; })} />
        </>
      ) : <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>A map needs exactly 2 numbers in the middle. Choose 2 in Design to see it.</Text>}
    </View>
  );
}

// A scribble that looks like no digit, to see it rebuilt badly.
const SCRIBBLE = Array.from({ length: 64 }, (_, i) => ((Math.floor(i / 8) + i) % 3 === 0 ? 1 : 0));

export function Test({ sim, c, width }) {
  const first = sim.rebuild(sim.unseen[sim.shown].x).code;
  const [code, setCode] = useState(() => [...first].map((v) => Math.round(v * 10) / 10)), s = Math.min(150, (width - 48) / 2);
  const { picture } = sim.rebuild(SCRIBBLE), off = sim.miss(SCRIBBLE, picture), usual = sim.scores().unseen;
  return (
    <View style={styles.block}>
      <Heading c={c}>Invent a picture</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{sim.steps ? 'Choose the numbers yourself. The second half of the network draws them.' : 'Train it first, or it can only draw noise.'}</Text>
      <View style={{ alignItems: 'center', marginTop: 10 }}><Pixels values={sim.imagine(code)} size={s} label="The invented picture" /></View>
      {code.slice(0, 4).map((v, i) => (
        <View key={i} style={{ marginTop: 6 }}>
          <View style={styles.between}><Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Number {i + 1}</Text><Text style={{ color: c.ink, fontSize: 15 }}>{v.toFixed(1)}</Text></View>
          <Slider c={c} label={`Number ${i + 1}`} text={v.toFixed(1)} count={21} value={Math.round((v + 1) * 10)} onChange={(k) => setCode((old) => old.map((o, j) => (j === i ? k / 10 - 1 : o)))} />
        </View>
      ))}
      {code.length > 4 && <Text style={{ color: c.soft, fontSize: 14 }}>The other {code.length - 4} numbers stay as they were for the picture above.</Text>}
      <View style={{ marginTop: 18 }}><Heading c={c}>Something it never met</Heading></View>
      <Text style={[styles.body, { color: c.soft }]}>A striped pattern is no digit. Its copy is off by {(off * 100).toFixed(0)}% a pixel. A usual digit is off by {(usual * 100).toFixed(0)}%. That gap is how an autoencoder spots the unusual.</Text>
      <View style={{ flexDirection: 'row', gap: 16, marginTop: 10 }}><Pixels values={SCRIBBLE} size={s} label="A striped pattern" /><Pixels values={picture} size={s} label="Its copy" /></View>
    </View>
  );
}
