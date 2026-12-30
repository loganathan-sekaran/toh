// One lesson's training picture on a page of its own, to be looked at before it goes into the app. Not part of the app.
//   for a moment, let index.js hold only: import './scripts/Review'; and export it for the web.
import { useEffect, useState } from 'react';
import { Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { registerRootComponent } from 'expo';
import { SPEED_NAMES, useSim } from '../useSim';
import { BY_KEY } from '../lessons';
import { MEET } from '../meet';
import { Meet } from '../Meet';
import { LESSONS } from '../path';
import * as line from '../lessons/line-picture';
import { find, sides } from '../core/themes';

const lesson = BY_KEY.line, looks = sides(find('pico', []) || find());
const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches; };
function Review() {
  const [dark, setDark] = useState(isDark()), c = looks[dark ? 'dark' : 'light'], { width: whole, height } = useWindowDimensions(), width = Math.min(whole, 480), t = useSim(lesson, true, true), [met, setMet] = useState(false);
  useEffect(() => { const again = () => setDark(isDark()), watch = new MutationObserver(again), media = window.matchMedia('(prefers-color-scheme: dark)'); watch.observe(document.documentElement, { attributes: true }); media.addEventListener('change', again); return () => { watch.disconnect(); media.removeEventListener('change', again); }; }, []);
  useEffect(() => { document.body.style.background = c.page; }, [c]);
  const size = Math.round(Math.max(150, Math.min(300, width - 32, height * 0.36)));
  const Tap = ({ title, main, on, onPress, grow = true, label }) => (
    <Pressable onPress={onPress} accessibilityRole="button" accessibilityLabel={label} aria-pressed={on} style={{ flex: grow ? 1 : undefined, minHeight: 48, borderRadius: 14, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 12, backgroundColor: main || on ? c.accent : c.panel }}>
      <Text style={{ color: main || on ? c.onAccent : c.ink, fontSize: 16, fontWeight: '800' }}>{title}</Text>
    </Pressable>
  );
  const [which, setWhich] = useState(new URLSearchParams(window.location.search).get('m') || null), first = Number(new URLSearchParams(window.location.search).get('p') || 0);
  if (!which) return (
    <ScrollView key="list" style={{ backgroundColor: c.page }} contentContainerStyle={{ width, alignSelf: 'center', padding: 16, paddingBottom: 40 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 26, lineHeight: 32, fontWeight: '800' }}>Meet the models</Text>
      <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 6, marginBottom: 12 }}>Each model is explained before its training. Choose one.</Text>
      {LESSONS.filter((l) => MEET[l.key]).map((l) => (
        <Pressable key={l.key} onPress={() => setWhich(l.key)} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 56, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, paddingVertical: 8, marginBottom: 8, justifyContent: 'center', opacity: pressed ? 0.7 : 1 })}>
          <Text style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{l.name}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{l.kind}</Text>
        </Pressable>
      ))}
    </ScrollView>
  );
  const done = () => { if (which !== 'line') { setWhich(null); return; } setMet(true); t.start(t.settings, t.seed); t.setPlaying(true); };
  if (which !== 'line' || !met) return (
    <View key={which} style={{ flex: 1, backgroundColor: c.page }}>
      <View style={{ width, alignSelf: 'center', flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 16 }}>
        <Pressable onPress={() => { setMet(false); setWhich(null); }} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 16, fontWeight: '800' }}>‹ All models</Text></Pressable>
        <Text numberOfLines={1} style={{ flex: 1, textAlign: 'right', color: c.ink, fontSize: 16, fontWeight: '800' }}>{LESSONS.find((l) => l.key === which).name}</Text>
      </View>
      <Meet key={which} lesson={which} first={first} room={{ wide: width, high: height }} c={c} onDone={done} {...(which === 'line' ? {} : { finish: 'Back to all models', skip: 'Back to all models' })} />
    </View>
  );
  return (
    <ScrollView style={{ backgroundColor: c.page }} contentContainerStyle={{ width, alignSelf: 'center', paddingBottom: 40 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 24, lineHeight: 30, fontWeight: '800', paddingHorizontal: 16, paddingTop: 14, paddingBottom: 8 }}>One neuron at work</Text>
      <View style={{ paddingHorizontal: 16 }}><line.Stage sim={t.sim} marks={t.marks} size={size} width={width} c={c} /></View>
      <Text accessibilityLiveRegion="polite" style={{ color: c.ink, fontSize: 15, lineHeight: 20, minHeight: 80, paddingHorizontal: 16, marginTop: 10 }}>{lesson.status(t.sim, t.settings)}</Text>
      <View style={{ flexDirection: 'row', gap: 10, paddingHorizontal: 16 }}>
        <Tap main title={t.playing ? 'Pause' : t.sim.steps || t.sim.round ? 'Go on' : 'Train'} onPress={() => t.setPlaying(!t.playing)} />
        <Tap title={t.parts ? 'Next part ›' : 'One step'} onPress={t.step} />
      </View>
      <View style={{ flexDirection: 'row', gap: 6, paddingHorizontal: 16, marginTop: 10 }}>{[0, 1, 2, 3].map((k) => <Tap key={k} title={SPEED_NAMES[k].replace('Very slow', 'Parts')} label={`Speed: ${SPEED_NAMES[k]}`} on={t.speed === k} onPress={() => t.setSpeed(k)} />)}</View>
      <View style={{ flexDirection: 'row', gap: 6, paddingHorizontal: 16, marginTop: 6 }}>
        <Tap title="Explain again" onPress={() => { t.setPlaying(false); setMet(false); }} />
        <Tap title="All models" onPress={() => { t.setPlaying(false); setMet(false); setWhich(null); }} />
        <Tap title="Start again" onPress={() => t.start({ ...t.settings }, t.seed + 1)} />
        <Tap title={t.settings.rate === 0.7 ? 'Rate 0.1' : 'Rate 0.7'} onPress={() => t.start({ ...t.settings, rate: t.settings.rate === 0.7 ? 0.1 : 0.7 })} />
      </View>
      <View style={{ paddingHorizontal: 16 }}>
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>Correction {t.sim.steps}, learning rate {t.settings.rate}. The first two corrections go part by part, then it speeds up. "Parts" keeps showing every part.</Text>
        <line.Watch sim={t.sim} c={c} />
      </View>
    </ScrollView>
  );
}
registerRootComponent(Review);
