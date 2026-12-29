// The Lab: the learner's own use cases. Each is led through seven steps, from saying what it
// should do to a working model and a reading of what went wrong.
import { useEffect, useMemo, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { KINDS, LabRun, N, advice, counts, create, diagnose, missing, pack, split, starter, unpack } from './core/lab';
import { MODELS as PICTURE_MODELS } from './core/digits';
import { MODELS as WORD_MODELS } from './core/mood';
import { Pad } from './DigitsLesson';
import { Stage as MazeStage } from './lessons/maze-picture';
import { Weighed } from './lessons/mood-picture';
import { GROUPS, Pixels } from './Plot';
import { Measure, Trend, Verdict } from './Scores';
import { Mascot } from './Mascot';
import { Prop } from './Prop';
import { sound } from './sounds';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { useName } from './useName';
import { TURNS } from './core/turns';
import { useTurns } from './useTurns';
import { useWay } from './useWay';
import { POINTS } from './core/journey';
import { Button, Chances, Choices, Field, Heading, Slider, percent, styles } from './ui';

const STEPS = {
  other: ['What should it learn?', 'Give it examples', 'Keep some back', 'Choose a model', 'Choose the settings', 'Train it', 'How good is it?'],
  maze: ['What should it learn?', 'Build the maze', 'What counts as success?', 'Choose a model', 'Choose the settings', 'Let it try', 'How good is it?'],
};
// What the Professor is doing at each step but the last.
const POSES = ['note', 'point', 'read', 'think', 'build', 'look'];
// Which step a diagnosis sends you back to.
const GO = { examples: 1, model: 3, settings: 4 };
const TOOLS = [['#', 'Wall'], ['P', 'Pit'], ['.', 'Rub out'], ['S', 'Start'], ['G', 'Goal']];

const Say = ({ children, c }) => <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 6 }}>{children}</Text>;
const Tip = ({ children, c }) => <View style={{ borderLeftWidth: 4, borderColor: '#ef8a2b', paddingLeft: 10, marginTop: 10 }}><Text style={{ color: c.ink, fontSize: 15, lineHeight: 21 }}>{children}</Text></View>;

function Chips({ options, value, onChange, c, colours }) {
  return (
    <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
      {options.map(([key, label], i) => (
        <Pressable key={key} onPress={() => onChange(key)} role="radio" aria-checked={value === key}
          style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, justifyContent: 'center', borderWidth: 2, borderColor: value === key ? (colours ? GROUPS[i] : c.accent) : c.line, backgroundColor: value === key ? c.panel : 'transparent' }}>
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: value === key ? '800' : '500' }}>{label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

// ------------------------------------------------------------------ the seven steps
function Name({ p, set, c }) {
  const label = (k, text) => set({ labels: p.labels.map((l, i) => (i === k ? text : l)) });
  return (
    <>
      <Say c={c}>{p.kind === 'maze' ? 'A learner should find the way through a maze that you build. Give it a name.' : `Say in a few words what it should tell apart. A good first task has clear differences${p.kind === 'pictures' ? ', such as circles and crosses' : ', such as polite and rude'}.`}</Say>
      <Field c={c} label="Name of your use case" value={p.name} onChange={(name) => set({ name })} placeholder="Name of your use case" max={30} />
      {p.labels.map((l, k) => <Field key={k} c={c} label={`Name of group ${k + 1}`} value={l} onChange={(t) => label(k, t)} placeholder={`Group ${k + 1}`} max={16} />)}
      {p.kind === 'pictures' && (
        <View style={styles.buttons}>
          <Button c={c} title="Add a group" disabled={p.labels.length >= 4} onPress={() => set({ labels: [...p.labels, ''] })} />
          <Button c={c} title="Remove the last" disabled={p.labels.length <= 2} onPress={() => set({ labels: p.labels.slice(0, -1), examples: p.examples.filter((e) => e.label < p.labels.length - 1) })} />
        </View>
      )}
      {p.examples.length === 0 && (
        <View style={{ marginTop: 20 }}>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>In a hurry? Start from a ready-made one and change it as you like.</Text>
          <View style={styles.buttons}><Button c={c} title={`Use "${starter(p.kind).name}"`} onPress={() => set(starter(p.kind))} /></View>
        </View>
      )}
    </>
  );
}

function Examples({ p, set, c, width }) {
  const [label, setLabel] = useState(0), [text, setText] = useState(''), [drawn, setDrawn] = useState(null), [round, setRound] = useState(0);
  const c_ = counts(p), full = p.examples.length >= 120, group = Math.min(label, p.labels.length - 1);
  const add = (e) => { if (!full) set({ examples: [...p.examples, { ...e, label: group }] }); };
  const drop = (k) => set({ examples: p.examples.filter((_, i) => i !== k) });
  const addText = () => { if (text.trim().length < 2) return; add({ text: text.trim() }); setText(''); };
  const ink = drawn && drawn.some((v) => v > 0);
  return (
    <>
      <Say c={c}>{p.kind === 'pictures' ? 'Choose a group, draw one, add it. Vary them: bigger, smaller, a little to the side. The model can only learn the kinds of change you show it.' : 'Choose a group, type a sentence, add it. Use different words for the same thing. The model knows only words it has met.'}</Say>
      <Chips c={c} colours value={String(group)} onChange={(k) => setLabel(Number(k))} options={p.labels.map((l, k) => [String(k), `${l || `Group ${k + 1}`} (${c_[k]})`])} />
      {p.kind === 'pictures' ? (
        <>
          <Pad key={round} c={c} size={Math.min(200, width - 150)} paint={setDrawn} />
          <View style={styles.buttons}><Button c={c} main title={`Add to "${p.labels[group]}"`} disabled={!ink || full} onPress={() => { add({ x: pack(drawn) }); setDrawn(null); setRound((n) => n + 1); }} /></View>
        </>
      ) : (
        <>
          <Field c={c} label="A sentence" value={text} onChange={setText} placeholder={`A sentence that is "${p.labels[group]}"`} onSubmit={addText} />
          <View style={styles.buttons}><Button c={c} main title={`Add to "${p.labels[group]}"`} disabled={text.trim().length < 2 || full} onPress={addText} /></View>
        </>
      )}
      {advice(p).map((t) => <Tip key={t} c={c}>{t}</Tip>)}
      {p.labels.map((l, k) => (
        <View key={k} style={{ marginTop: 16 }}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{l} <Text style={{ color: c.soft, fontWeight: '500' }}>{c_[k]}</Text></Text>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 6 }}>
            {p.examples.map((e, i) => (e.label !== k ? null : (
              <Pressable key={i} onPress={() => drop(i)} accessibilityRole="button" accessibilityLabel={`Remove example ${e.text || i + 1}`} style={p.kind === 'pictures' ? { borderWidth: 2, borderColor: GROUPS[k], borderRadius: 6 } : { borderRadius: 8, backgroundColor: c.panel, paddingHorizontal: 10, minHeight: 40, justifyContent: 'center' }}>
                {p.kind === 'pictures' ? <Pixels values={unpack(e.x)} size={44} /> : <Text style={{ color: c.ink, fontSize: 15 }}>{e.text}</Text>}
              </Pressable>
            )))}
          </View>
        </View>
      ))}
      {p.examples.length > 0 && <Text style={{ color: c.soft, fontSize: 14, marginTop: 10 }}>Tap an example to remove it.{full ? ' 120 is the most it can hold.' : ''}</Text>}
    </>
  );
}

function Build({ p, set, c, width }) {
  const [tool, setTool] = useState('#'), cell = Math.floor(Math.min(320, width - 32) / N);
  const put = (i, j) => {
    const now = p.map[i][j]; if (now === 'S' || now === 'G') return; // move these by placing them elsewhere
    const single = tool === 'S' || tool === 'G', want = tool === now && !single ? '.' : tool;
    set({ map: p.map.map((row, a) => [...row].map((w, b) => (a === i && b === j ? want : single && w === tool ? '.' : w)).join('')) });
  };
  return (
    <>
      <Say c={c}>Choose what to place, then tap squares. The learner never sees this plan. It has to bump into the walls itself.</Say>
      <Chips c={c} value={tool} onChange={setTool} options={TOOLS} />
      <View style={{ alignSelf: 'center', marginTop: 14, borderRadius: 8, overflow: 'hidden', borderWidth: 2, borderColor: c.board }}>
        {p.map.map((row, i) => (
          <View key={i} style={{ flexDirection: 'row' }}>
            {[...row].map((w, j) => (
              <Pressable key={j} onPress={() => put(i, j)} accessibilityRole="button" accessibilityLabel={`Row ${i + 1}, column ${j + 1}: ${{ '#': 'wall', P: 'pit', S: 'start', G: 'goal', '.': 'free' }[w]}`}
                style={{ width: cell, height: cell, borderWidth: 0.5, borderColor: c.line, alignItems: 'center', justifyContent: 'center', backgroundColor: { '#': c.board, P: c.circles, S: GROUPS[1], G: c.best }[w] || c.panel }}>
                {w !== '.' && w !== '#' && <Text style={{ color: '#ffffff', fontSize: 12, fontWeight: '800' }}>{{ P: 'pit', S: 'start', G: 'goal' }[w]}</Text>}
              </Pressable>
            ))}
          </View>
        ))}
      </View>
    </>
  );
}

function HoldBack({ p, set, c }) {
  if (p.kind === 'maze') return (
    <>
      <Say c={c}>With drawings or sentences you would keep some examples back, to test on something new. Here there is only this one maze, so nothing can be kept back.</Say>
      <Say c={c}>Success is measured in another way: does it reach the goal, and how much longer is its route than the shortest safe one?</Say>
      <Tip c={c}>Change one wall afterwards, and it has to learn again. It knows this maze, not mazes in general.</Tip>
    </>
  );
  const { train, test } = split(p);
  return (
    <>
      <Say c={c}>If you test it on examples it has learned from, a perfect score may be nothing but memory. So some examples are locked away before training.</Say>
      <View style={[styles.between, { marginTop: 14 }]}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Keep back</Text><Text style={{ color: c.ink, fontSize: 16 }}>1 in {p.settings.hold}</Text></View>
      <Slider c={c} label="Keep back" text={`1 in ${p.settings.hold}`} count={4} value={5 - p.settings.hold} onChange={(v) => set({ settings: { ...p.settings, hold: 5 - v } })} />
      <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{train.length} to learn from, {test.length} for the test. More for the test makes the score more trustworthy, but leaves less to learn from.</Text>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 16 }}>Locked away for the test</Text>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 6 }}>
        {test.map((e, i) => (p.kind === 'pictures' ? <View key={i} style={{ borderWidth: 2, borderColor: GROUPS[e.label], borderRadius: 6 }}><Pixels values={unpack(e.x)} size={44} /></View> : <View key={i} style={{ borderRadius: 8, backgroundColor: c.panel, padding: 8 }}><Text style={{ color: c.ink, fontSize: 15 }}>{e.text} <Text style={{ color: c.soft }}>({p.labels[e.label]})</Text></Text></View>))}
      </View>
    </>
  );
}

function Model({ p, set, c }) {
  if (p.kind === 'maze') return (
    <>
      <Say c={c}>There are 64 squares and 4 ways to go from each. That is few enough to keep a note for every one, so a table is the right choice. It is called Q-learning.</Say>
      <Say c={c}>A network would be needed if there were too many situations to list, as in chess.</Say>
    </>
  );
  const { train } = split(p), pictures = p.kind === 'pictures', small = train.length < 30;
  return (
    <>
      <Say c={c}>{pictures ? 'Ask what your examples look like. They are pictures, where neighbouring points belong together. That speaks for a convolutional network.' : 'Does the order of the words matter for your task? If "not good" and "good" belong to different groups, single words will not do.'}</Say>
      {pictures && small && <Tip c={c}>You have only {train.length} examples to learn from. With so few, "Nearest example" is a strong rival. Train both and compare.</Tip>}
      <Choices c={c} options={pictures ? PICTURE_MODELS : WORD_MODELS} value={p.settings.model} onChange={(model) => set({ settings: { ...p.settings, model } })} />
    </>
  );
}

const DIALS = {
  pictures: [['rate', 'Learning rate', [0.01, 0.03, 0.1, 0.3], 'Start with 0.1. If the score jumps about, go lower. If nothing happens, go higher.']],
  sentences: [['rate', 'Learning rate', [0.1, 0.3, 1, 3], 'Start with 1. Most words turn up rarely, so each one needs a good push.']],
  maze: [['curiosity', 'Curiosity', [0, 0.05, 0.1, 0.3, 0.6], 'How often it tries a random way. Start with 0.1.'], ['patience', 'Patience', [0.5, 0.8, 0.9, 0.95, 0.99], 'The longer the way to the goal, the more patience it needs.'], ['slip', 'Slippery floor', [0, 0.1, 0.3], 'How often a move goes wrong. Interesting if you built pits.']],
};
function Dials({ p, set, c }) {
  const change = (key, v) => set({ settings: { ...p.settings, [key]: v } }), idle = p.settings.model === 'nearest';
  return (
    <>
      <Say c={c}>Begin with the values given here. Later, change one thing at a time, or you will not know what helped.</Say>
      {idle && <Tip c={c}>"Nearest example" only stores what it sees, so the learning rate does nothing for it.</Tip>}
      {DIALS[p.kind].map(([key, name, values, help]) => (
        <View key={key} style={{ marginTop: 14 }}>
          <View style={styles.between}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{name}</Text><Text style={{ color: c.ink, fontSize: 16 }}>{p.settings[key]}</Text></View>
          <Slider c={c} label={name} text={String(p.settings[key])} count={values.length} value={values.indexOf(p.settings[key])} onChange={(i) => change(key, values[i])} />
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{help}</Text>
        </View>
      ))}
      {p.kind === 'pictures' && (
        <View style={{ marginTop: 16 }}>
          <Button c={c} title={p.settings.moved ? 'Moved copies: on' : 'Moved copies: off'} onPress={() => change('moved', !p.settings.moved)} />
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>When on, each drawing is nudged by up to a point before it is shown. A cheap way to get more variety out of few examples.</Text>
        </View>
      )}
    </>
  );
}

function Train({ p, run, marks, playing, setPlaying, restart, c, width }) {
  const maze = p.kind === 'maze', now = marks[marks.length - 1], key = maze ? 'arrived' : 'test';
  return (
    <>
      <Say c={c}>{maze ? 'Each attempt runs from the start until the goal, a pit, or 200 moves.' : 'It sees a handful of your examples, guesses, and is corrected. The test examples are only used for the score.'}</Say>
      {maze && <View style={{ marginTop: 10 }}><MazeStage sim={run.inner} size={Math.min(300, width - 32)} c={c} /></View>}
      <View style={styles.buttons}>
        <Button c={c} main grow title={playing ? 'Pause' : run.steps === 0 ? 'Start' : 'Go on'} onPress={() => setPlaying(!playing)} />
        <Button c={c} grow title="From scratch" disabled={run.steps === 0} onPress={restart} />
      </View>
      <Text accessibilityLiveRegion="polite" style={{ color: c.soft, fontSize: 15, marginTop: 10 }}>{run.steps} {maze ? 'attempts' : 'corrections'} so far. Planned: {run.goalSteps}.</Text>
      {!maze && <Measure name="Right on its own examples" value={percent(now.training)} share={now.training} colour={c.accent} c={c}>What it has learned from.</Measure>}
      <Measure name={maze ? 'Attempts that reached the goal' : 'Right on the ones you kept back'} value={percent(now[key])} share={now[key]} colour={c.best} c={c}>{maze ? 'Out of the last 20.' : 'This is the score that counts.'}</Measure>
      {marks.length > 2 && <Trend values={marks.map((m) => m[key])} top={1} colour={c.best} at={marks.length - 1} c={c} />}
    </>
  );
}

function Result({ p, run, go, c, width }) {
  const { called } = useName();
  const [text, setText] = useState(''), [drawn, setDrawn] = useState(null);
  if (run.steps === 0) return <Say c={c}>It has not been trained yet. Go back one step and press Start.</Say>;
  const verdict = diagnose(p, run), wrong = p.kind === 'maze' ? [] : run.mistakes(), s = run.scores();
  const show = (input) => <Chances c={c} rows={run.chances(input).map((share, k) => [p.labels[k], share, GROUPS[k]])} />;
  return (
    <>
      {!!called && <Text style={{ color: c.accent, fontSize: 16, fontWeight: '800', marginBottom: 4 }}>{called}, this is your result</Text>}
      <Verdict verdict={verdict} c={c} />
      {verdict.go && <View style={styles.buttons}><Button c={c} main title={`Go back to "${STEPS[p.kind === 'maze' ? 'maze' : 'other'][GO[verdict.go]]}"`} onPress={() => go(GO[verdict.go])} /></View>}
      {p.kind === 'maze' ? <View style={{ marginTop: 14 }}><MazeStage sim={run.inner} size={Math.min(300, width - 32)} c={c} /></View> : (
        <>
          <Text style={{ color: c.soft, fontSize: 15, marginTop: 10 }}>{percent(s.training)} right on its own examples, {percent(s.test)} on the {run.test.length} kept back.</Text>
          {wrong.length > 0 && (
            <View style={{ marginTop: 14 }}>
              <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>What it got wrong in the test</Text>
              {wrong.slice(0, 6).map((e, i) => (
                <View key={i} style={{ flexDirection: 'row', alignItems: 'center', gap: 10, marginTop: 8 }}>
                  {p.kind === 'pictures' ? <Pixels values={e.x} size={48} /> : <Text style={{ flex: 1, color: c.ink, fontSize: 15 }}>"{e.text}"</Text>}
                  <Text style={{ flex: 1, color: c.soft, fontSize: 15 }}>is {p.labels[e.truth]}, it says {p.labels[e.says]}</Text>
                </View>
              ))}
            </View>
          )}
          <View style={{ marginTop: 20 }}><Heading c={c}>Try something new</Heading></View>
          {p.kind === 'pictures' ? (
            <><Pad c={c} size={Math.min(200, width - 150)} paint={setDrawn} />{drawn && drawn.some((v) => v > 0) && show(drawn)}</>
          ) : (
            <><Field c={c} label="A new sentence" value={text} onChange={setText} placeholder="A sentence it has not seen" />{text.trim().length > 1 && <><View style={{ marginTop: 12 }}><Weighed read={run.inner.read(text)} c={c} /></View>{show(text)}</>}</>
          )}
        </>
      )}
    </>
  );
}

// ------------------------------------------------------------------ one use case
function Project({ p, set, close, remove, c, width, bottom, active }) {
  const [playing, setPlaying] = useState(false), [seed, setSeed] = useState(1), [, redraw] = useState(0), [sure, setSure] = useState(false);
  const trip = useJourney(), scroller = useRef(null), names = STEPS[p.kind === 'maze' ? 'maze' : 'other'], step = p.step, gap = missing(p);
  // A new model whenever the examples or the settings change. Nothing to train on: no model.
  const key = JSON.stringify([p.examples, p.map, p.settings, p.labels.length]);
  const box = useMemo(() => { if (gap) return null; const run = new LabRun(p, seed); return { run, marks: [run.scores()] }; }, [key, seed, !gap]);
  const go = (to) => { setPlaying(false); setSure(false); set({ step: to }); if (scroller.current) scroller.current.scrollTo({ y: 0, animated: false }); };
  useEffect(() => { if (!active) setPlaying(false); }, [active]);
  useEffect(() => { setPlaying(false); }, [box]);
  useEffect(() => {
    if (!playing || !box) return undefined;
    const { run } = box, until = run.steps >= run.goalSteps ? run.steps + run.goalSteps : run.goalSteps, each = Math.max(1, Math.round(run.goalSteps / 50));
    const timer = setInterval(() => {
      for (let i = 0; i < each && run.steps < until; i++) run.step();
      box.marks.push(run.scores()); if (box.marks.length > 120) box.marks = box.marks.filter((_, i) => i % 2 === 0);
      if (run.steps >= until) { setPlaying(false); const works = diagnose(p, run).good; sound(works ? 'pass' : 'again'); trip.learned(works ? POINTS.made : POINTS.training, `lab-${p.id}`); if (works) trip.made(); }
      redraw((n) => n + 1);
    }, 110);
    return () => clearInterval(timer);
  }, [playing, box]);
  // Steps from the third on need a complete set of examples.
  const blocked = step >= 1 && gap, shared = { p, set, c, width };
  const early = step === 0 && p.kind !== 'maze' && p.labels.some((l) => !l.trim()) ? 'Give every group a name.' : null;
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={close} accessibilityRole="button" accessibilityLabel="Back to the Lab" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lab</Text></Pressable>
        <Text accessibilityRole="header" numberOfLines={1} style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>{p.name || KINDS[p.kind].name}</Text>
      </View>
      <View style={{ flexDirection: 'row', gap: 4, paddingHorizontal: 16 }}>
        {names.map((n, i) => <Pressable key={n} onPress={() => (i <= step || !(gap && i > 1)) && !(early && i > 0) && go(i)} accessibilityRole="button" accessibilityLabel={`Step ${i + 1}: ${n}`} style={{ flex: 1, height: 28, justifyContent: 'center' }}><View style={{ height: 8, borderRadius: 4, backgroundColor: i < step ? c.best : i === step ? c.accent : c.panel }} /></Pressable>)}
      </View>
      <ScrollView ref={scroller} style={{ flex: 1 }} keyboardShouldPersistTaps="handled" contentContainerStyle={{ paddingHorizontal: 16, paddingBottom: 24 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, marginTop: 4 }}>
          <Mascot pose={step === 6 ? (box && box.run.steps > 0 && diagnose(p, box.run).good ? 'cap' : 'oops') : POSES[step]} size={76} />
          <View style={{ flex: 1 }}>
            <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Step {step + 1} of {names.length}</Text>
            <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 23, lineHeight: 29, fontWeight: '800' }}>{names[step]}</Text>
          </View>
        </View>
        {step === 0 && <Name {...shared} />}
        {step === 1 && (p.kind === 'maze' ? <Build {...shared} /> : <Examples {...shared} />)}
        {step === 2 && <HoldBack {...shared} />}
        {step === 3 && <Model {...shared} />}
        {step === 4 && <Dials {...shared} />}
        {step === 5 && box && <Train {...shared} run={box.run} marks={box.marks} playing={playing} setPlaying={setPlaying} restart={() => setSeed((s) => s + 1)} />}
        {step === 6 && box && <Result {...shared} run={box.run} go={go} />}
        {(blocked || early) && <Tip c={c}>{early || gap}</Tip>}
        {step === 0 && (
          <View style={{ marginTop: 30 }}>
            {sure ? <View style={styles.buttons}><Button c={c} title="Yes, delete it" onPress={remove} /><Button c={c} title="Keep it" onPress={() => setSure(false)} /></View>
              : <Pressable onPress={() => setSure(true)} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.circles, fontSize: 15, fontWeight: '700' }}>Delete this use case</Text></Pressable>}
          </View>
        )}
      </ScrollView>
      <View style={{ flexDirection: 'row', gap: 8, paddingHorizontal: 16, paddingTop: 8, paddingBottom: bottom + 8, borderTopWidth: 1, borderColor: c.line }}>
        <Button c={c} grow title="‹ Back" disabled={step === 0} onPress={() => go(step - 1)} />
        {step < 6 ? <Button c={c} main={step !== 5 || (box && box.run.steps > 0)} grow title="Next ›" disabled={!!blocked || !!early} onPress={() => go(step + 1)} /> : <Button c={c} main grow title="Done" onPress={close} />}
      </View>
    </View>
  );
}

export function Lab({ c, width, bottom, active, onBack }) {
  const [lab, change] = useStored('lab'), [open, setOpen] = useState(null), turns = useTurns(), way = useWay();
  const later = TURNS.filter((t) => !turns.includes(t) && way.lessons.some((l) => l.level === t.level));
  const p = lab.projects.find((x) => x.id === open);
  const set = (fields) => change((old) => ({ ...old, projects: old.projects.map((x) => (x.id === open ? { ...x, ...fields } : x)) }));
  const start = (kind) => { const id = Date.now(); change((old) => ({ ...old, projects: [...old.projects, create(kind, id)] })); setOpen(id); };
  if (p) return <Project key={p.id} p={p} set={set} close={() => setOpen(null)} remove={() => { setOpen(null); change((old) => ({ ...old, projects: old.projects.filter((x) => x.id !== p.id) })); }} c={c} width={width} bottom={bottom} active={active} />;
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text></Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>The Lab</Text>
      </View>
      <ScrollView contentContainerStyle={{ paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 12 }}>
          <Mascot pose="build" size={110} />
          <Text style={{ flex: 1, color: c.ink, fontSize: 16, lineHeight: 23 }}>Pico here. Now it is your turn. Think of something a machine could learn, and I will lead you to a working model in seven steps.</Text>
        </View>
        {lab.projects.length > 0 && <View style={{ marginTop: 18 }}><Heading c={c}>Your use cases</Heading></View>}
        {lab.projects.map((x) => (
          <Pressable key={x.id} onPress={() => setOpen(x.id)} accessibilityRole="button" style={{ borderRadius: 14, backgroundColor: c.panel, padding: 14, marginTop: 10 }}>
            <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>{x.name || 'No name yet'}</Text>
            <Text style={{ color: c.soft, fontSize: 15, marginTop: 2 }}>{KINDS[x.kind].name}{x.kind === 'maze' ? '' : `, ${x.examples.length} examples`}. Step {x.step + 1} of 7.</Text>
          </Pressable>
        ))}
        <View style={{ marginTop: 22 }}><Heading c={c}>Start a new one</Heading></View>
        {turns.map((t) => [t.kind, KINDS[t.kind]]).map(([kind, k]) => (
          <Pressable key={kind} onPress={() => start(kind)} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 14, borderWidth: 2, borderColor: c.accent, padding: 12, marginTop: 10 }}>
            <Prop name={{ pictures: 'digits', sentences: 'mood', maze: 'maze' }[kind]} size={76} />
            <View style={{ flex: 1 }}>
              <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>{k.name}</Text>
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 2 }}>{k.about}</Text>
            </View>
          </Pressable>
        ))}
        {later.map((t) => <Text key={t.kind} style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>{KINDS[t.kind].name}: opens when you finish {way.levels[t.level].name}.</Text>)}
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 16 }}>What you make stays on this device, unless you make a backup.</Text>
      </ScrollView>
    </View>
  );
}
