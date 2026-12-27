// The look of the captions, in Settings: colours, and how much of the scene shows through. A piece
// of a lesson shows every change at once.
import { useEffect, useState } from 'react';
import { Image, Pressable, ScrollView, Text, View } from 'react-native';
import { COLOURS, USUAL, captionLook } from './core/captions';
import { textOn } from './core/themes';
import { MODELS } from './models';
import { sound } from './sounds';
import { useStored } from './store';
import { Button, Slider, styles } from './ui';

// The box of the captions. Its children are given the style of the text.
export function CaptionBox({ look, size, children, style }) {
  return <View style={[{ maxWidth: 780, borderRadius: 12, backgroundColor: look.box, paddingHorizontal: 14, paddingVertical: 7 }, style]}>{children({ color: look.ink, textAlign: 'center', fontSize: size, lineHeight: size * 1.36, fontWeight: '700' })}</View>;
}
// A soft edge around the letters keeps them readable over whatever shows through. It is set on each
// piece and not on the whole text, because letters on a highlight are better without.
export const edgeOf = (look) => (look.clear > 15 ? { textShadowColor: look.edge, textShadowOffset: { width: 0, height: 0 }, textShadowRadius: 5 } : null);

const SAMPLE = 'The words are marked while Pico speaks.'.split(' ');
function Preview({ look, c }) {
  const [at, setAt] = useState(0);
  useEffect(() => { const timer = setInterval(() => setAt((n) => (n + 1) % SAMPLE.length), 520); return () => clearInterval(timer); }, []);
  return (
    <View accessible accessibilityRole="image" accessibilityLabel="How the captions look" style={{ height: 120, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, marginTop: 12, alignItems: 'center', justifyContent: 'flex-end', padding: 10 }}>
      <View style={{ position: 'absolute', left: 0, right: 0, top: 8, flexDirection: 'row', justifyContent: 'space-evenly' }}>
        {['writer', 'rules', 'laptop'].map((name) => <Image key={name} source={MODELS[name][0]} style={{ height: 96, width: 96 * MODELS[name][1] }} resizeMode="contain" />)}
      </View>
      <CaptionBox look={look} size={19}>{(text) => (
        <Text style={text}>{SAMPLE.map((word, i) => <Text key={i}><Text style={(i === at && look.word) || look.sentence || edgeOf(look)}>{word}</Text>{i < SAMPLE.length - 1 ? <Text style={look.sentence}> </Text> : null}</Text>)}</Text>
      )}</CaptionBox>
    </View>
  );
}

function Pick({ title, value, onChange, extra = [], c }) {
  return (
    <View style={{ marginTop: 12 }}>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{title}</Text>
      <ScrollView horizontal showsHorizontalScrollIndicator={false} accessibilityRole="radiogroup" accessibilityLabel={title} contentContainerStyle={{ gap: 8, paddingRight: 16 }} style={{ marginTop: 6, marginHorizontal: -16, paddingLeft: 16 }}>
        {[...extra, ...COLOURS].map(([key, name, show]) => {
          const on = value === key, bare = key === 'none', colour = show || key;
          return (
            <Pressable key={key} onPress={() => { sound('pick'); onChange(key); }} role="radio" aria-checked={on} aria-label={name}
              style={{ minWidth: 44, height: 44, borderRadius: 22, paddingHorizontal: extra.some(([k]) => k === key) ? 14 : 0, alignItems: 'center', justifyContent: 'center', backgroundColor: bare ? c.panel : colour, borderWidth: on ? 4 : 1.5, borderColor: on ? c.accent : c.soft }}>
              <Text style={{ color: bare ? c.ink : textOn(colour), fontSize: 15, fontWeight: '800' }}>{extra.some(([k]) => k === key) ? name : on ? '✓' : ''}</Text>
            </Pressable>
          );
        })}
      </ScrollView>
    </View>
  );
}

// `part` shows a half of it, each with the piece of a lesson: 'box' the transparency and the colours of
// the text and its background, 'marks' the two highlights. Left out, everything.
export function CaptionLook({ c, part }) {
  const [{ caption }, change] = useStored('settings'), now = { ...USUAL, ...caption }, look = captionLook(caption, c.pop), set = (fields) => change({ caption: { ...now, ...fields } });
  const none = ['none', 'None'], box = part !== 'marks', marks = part !== 'box';
  return (
    <View style={styles.block}>
      <Preview look={look} c={c} />
      {box && <View style={[styles.between, { marginTop: 12 }]}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Background transparency</Text><Text style={{ color: c.ink, fontSize: 16 }}>{look.clear}%</Text></View>}
      {box && <Slider c={c} label="Background transparency" text={`${look.clear} percent`} count={11} value={Math.round(look.clear / 10)} onChange={(k) => set({ clear: 10 * k })} />}
      {box && <Pick c={c} title="Text colour" value={now.ink} onChange={(ink) => set({ ink })} />}
      {box && <Pick c={c} title="Background colour" value={now.back} onChange={(back) => set({ back })} />}
      {marks && <Pick c={c} title="Highlight for the current sentence" value={now.sentence} onChange={(sentence) => set({ sentence })} extra={[none]} />}
      {marks && <Pick c={c} title="Highlight for the current word" value={now.word} onChange={(word) => set({ word })} extra={[['theme', 'Theme', c.pop], none]} />}
      {marks && <View style={{ flexDirection: 'row', marginTop: 14 }}><Button c={c} title="Back to the usual look" onPress={() => set(USUAL)} /></View>}
    </View>
  );
}
