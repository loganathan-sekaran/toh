// The explanation of each model and its training on a page of its own, to be looked at before it goes into the app. Not part of the app.
//   for a moment, let index.js hold only: import './scripts/Review'; and export it for the web.
import { useEffect, useState } from 'react';
import { Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { registerRootComponent } from 'expo';
import { SPEED_NAMES, useSim } from '../useSim';
import { useDigits } from '../useDigits';
import { useTrainer } from '../useTrainer';
import { BY_KEY } from '../lessons';
import { PICTURES } from '../lessons/pictures';
import { BOARDS } from '../boards';
import { GAMES } from '../games';
import { MEET } from '../meet';
import { Meet } from '../Meet';
import { AtWork, Course } from '../AtWork';
import { SEE, seePuzzle } from '../core/atwork';
import { LESSONS } from '../path';
import * as line from '../lessons/line-picture';
import { find, sides } from '../core/themes';

const looks = sides(find('pico', []) || find()), asked = new URLSearchParams(window.location.search);
const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches; };
const SMALL = ['boundary', 'flowers', 'diffusion', 'gan', 'tree', 'chess', 'maze'];

function Tap({ title, main, on, onPress, label, c }) {
  return (
    <Pressable onPress={onPress} accessibilityRole="button" accessibilityLabel={label} aria-pressed={on} style={{ flex: 1, minHeight: 48, borderRadius: 14, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 8, backgroundColor: main || on ? c.accent : c.panel }}>
      <Text numberOfLines={1} style={{ color: main || on ? c.onAccent : c.ink, fontSize: 15, fontWeight: '800' }}>{title}</Text>
    </Pressable>
  );
}
const Row = ({ children }) => <View style={{ flexDirection: 'row', gap: 8, marginTop: 10 }}>{children}</View>;
// `picture`, what is said, and the buttons: the same for all three kinds of training.
function Frame({ c, picture, said, t, step, more, begun }) {
  useEffect(() => { t.setPlaying(true); }, []);
  return (
    <View>
      {picture}
      <Text accessibilityLiveRegion="polite" style={{ color: c.ink, fontSize: 16, lineHeight: 22, minHeight: 92, marginTop: 10 }}>{said}</Text>
      <Row><Tap c={c} main title={t.playing ? 'Pause' : begun ? 'Go on' : 'Train'} onPress={() => t.setPlaying(!t.playing)} /><Tap c={c} title={step} onPress={t.step || t.stepOnce} /></Row>
      {more}
    </View>
  );
}
function Trained({ lesson, c, wide, size }) {
  const see = SEE[lesson.key], t = useSim(lesson, true, true, see), { Stage, Watch } = PICTURES[lesson.key], round = see && t.sim.slow && t.sim.round, view = see ? round || see(t.sim) : null, part = round ? t.sim.part : -1, shared = { sim: t.sim, settings: t.settings, marks: t.marks, c, width: wide + 32, show: t.show };
  const high = Math.round(Math.max(130, size * 0.6)), low = Math.round(Math.max(78, size * 0.46)), small = SMALL.includes(lesson.key), side = Math.min(high + low, Math.round(wide * 0.62));
  const picture = !view ? <line.Stage {...shared} size={size} /> : (
    <View>
      {!view.clusters && <AtWork view={view} sim={t.sim} part={part} turn={t.sim.steps} wide={wide} high={high} c={c} />}
      <View style={{ flexDirection: 'row', gap: 14, marginTop: 8 }}>
        {view.clusters && <AtWork view={view} sim={t.sim} part={part} high={side} c={c} />}
        {small && <View style={{ width: low }}><Stage {...shared} size={low} bare /></View>}
        <Course marks={t.marks} measure={lesson.measures.find((m) => m.main)} step={lesson.stepName} wide={view.clusters ? wide - side - 14 : small ? wide - low - 14 : wide} high={low} c={c} />
      </View>
    </View>
  );
  return <Frame c={c} t={t} picture={picture} begun={t.sim.steps > 0 || !!t.sim.round} step={t.parts ? 'Next part ›' : 'One step'} said={round ? round.say[Math.min(part, round.say.length - 1)] : lesson.status(t.sim, t.settings)} more={<>
    <Row>{[0, 1, 2, 3].map((k) => <Tap c={c} key={k} title={['Parts', 'Slow', 'Steady', 'Fast'][k]} label={`Speed: ${SPEED_NAMES[k]}`} on={t.speed === k} onPress={() => t.setSpeed(k)} />)}</Row>
    <Row><Tap c={c} title="Start again" onPress={() => { t.start({ ...t.settings }, t.seed + 1); t.setPlaying(true); }} /></Row>
    <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>The first corrections go part by part, then it speeds up. "Parts" keeps showing every part. Thick lines are large weights, green-blue for plus and violet for minus. Red is the error on its way back, green is what has just changed.</Text>
    {lesson.key === 'line' ? <line.Watch sim={t.sim} c={c} /> : view && !small && <View style={{ marginTop: 14 }}><Stage {...shared} size={220} /></View>}
    {lesson.key === 'tree' && <Watch {...shared} />}
  </>} />;
}
function Digits({ c, wide, size }) {
  const t = useDigits(true, true), { view } = t; if (!view || !view.atWork) return null;
  const { view: seen, part } = view.atWork;
  return <Frame c={c} t={t} begun={view.step > 0} step="Next part ›" said={part >= 0 ? seen.say[Math.min(part, seen.say.length - 1)] : seen.live}
    picture={<View><AtWork view={seen} sim={{ steps: view.step, slow: part >= 0 }} part={part} turn={view.step} wide={wide} high={Math.round(Math.max(130, size * 0.6))} c={c} /><View style={{ marginTop: 8 }}><Course marks={view.marks} measure={{ key: 'unseen', name: 'Pictures it has never seen, read rightly', better: 'high', format: (v) => `${Math.round(v * 100)}%`, share: (v) => v }} wide={wide} high={100} c={c} /></View></View>} />;
}
function Puzzle({ lesson, c, wide, size }) {
  const t = useTrainer(lesson), { view } = t; if (!view) return null;
  const Board = BOARDS[lesson], game = GAMES[lesson], seen = seePuzzle(view, game), stage = { attempt: 'stage 1. It tries, with what the network knows.', practice: 'stage 2. It practises by trying, and fills its notebook.', study: 'stage 3. The network studies the notebook: compare, trace the blame back, correct.' }[view.kind];
  return <Frame c={c} t={t} begun step="Step" said={`Attempt ${view.attempt}, ${stage}`} more={<Row><Tap c={c} title="Skip this stage" onPress={t.skip} /></Row>}
    picture={<View><Board view={view} c={c} width={wide} height={150} />{seen && <View style={{ marginTop: 8 }}><AtWork view={seen} sim={{ steps: view.practised }} part={seen.part} turn={`${view.attempt}-${view.kind}-${view.step}`} wide={wide} high={Math.round(Math.max(130, size * 0.6))} c={c} /></View>}</View>} />;
}

function Review() {
  const [dark, setDark] = useState(isDark()), c = looks[dark ? 'dark' : 'light'], { width: whole, height } = useWindowDimensions(), width = Math.min(whole, 480), wide = width - 32;
  const [which, setWhich] = useState(asked.get('m')), [met, setMet] = useState(asked.get('t') === '1'), size = Math.round(Math.max(150, Math.min(300, wide, height * 0.36)));
  useEffect(() => { const again = () => setDark(isDark()), watch = new MutationObserver(again), media = window.matchMedia('(prefers-color-scheme: dark)'); watch.observe(document.documentElement, { attributes: true }); media.addEventListener('change', again); return () => { watch.disconnect(); media.removeEventListener('change', again); }; }, []);
  useEffect(() => { document.body.style.background = c.page; }, [c]);
  const lesson = LESSONS.find((l) => l.key === which);
  if (!lesson) return (
    <ScrollView key="list" style={{ backgroundColor: c.page }} contentContainerStyle={{ width, alignSelf: 'center', padding: 16, paddingBottom: 40 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 26, lineHeight: 32, fontWeight: '800' }}>Meet the models</Text>
      <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 6, marginBottom: 12 }}>First each model is explained, then you see it learn. Choose one.</Text>
      {LESSONS.filter((l) => MEET[l.key]).map((l) => (
        <Pressable key={l.key} onPress={() => { setMet(false); setWhich(l.key); }} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 56, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, paddingVertical: 8, marginBottom: 8, justifyContent: 'center', opacity: pressed ? 0.7 : 1 })}>
          <Text style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{l.name}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{l.kind}</Text>
        </Pressable>
      ))}
    </ScrollView>
  );
  const top = (
    <View style={{ width, alignSelf: 'center', flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 16 }}>
      <Pressable onPress={() => setWhich(null)} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 16, fontWeight: '800' }}>‹ All models</Text></Pressable>
      <Text numberOfLines={1} style={{ flex: 1, textAlign: 'right', color: c.ink, fontSize: 16, fontWeight: '800' }}>{lesson.name}</Text>
    </View>
  );
  if (!met) return <View key={which} style={{ flex: 1, backgroundColor: c.page }}>{top}<Meet lesson={which} first={Number(asked.get('p') || 0)} room={{ wide: width, high: height }} c={c} onDone={() => setMet(true)} /></View>;
  return (
    <ScrollView key={`${which}-t`} style={{ backgroundColor: c.page }}>
      {top}
      <View style={{ width, alignSelf: 'center', paddingHorizontal: 16, paddingBottom: 40 }}>
        {BY_KEY[which] ? <Trained lesson={BY_KEY[which]} c={c} wide={wide} size={size} /> : which === 'digits' ? <Digits c={c} wide={wide} size={size} /> : <Puzzle lesson={which} c={c} wide={wide} size={size} />}
        <Row><Tap c={c} title="Explain it again" onPress={() => setMet(false)} /><Tap c={c} title="All models" onPress={() => setWhich(null)} /></Row>
      </View>
    </ScrollView>
  );
}
registerRootComponent(Review);
