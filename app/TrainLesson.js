// The screen for every lesson in lessons/: a picture of the model at work, play and step
// controls, and tabs for the ideas, scores, quiz and design. A lesson only brings its words,
// its settings and its picture.
import { useLessonTab } from './useLessonTab';
import { useEffect, useRef, useState } from 'react';
import { Text, View } from 'react-native';
import { Button, Choices, Heading, Segments, Slider, styles } from './ui';
import { Concepts } from './Concepts';
import { CONCEPTS } from './concepts';
import { illustrated } from './scenes';
import { DesignNotes } from './DesignNotes';
import { LessonShell } from './Shell';
import { useMeeting } from './Meet';
import { AtWork, Course, FRESH, MINUS, PLUS } from './AtWork';
import { BACK } from './Diagram';
import { SEE } from './core/atwork';
import { mainOf } from './core/tune';
import { shapeOf } from './core/advice';
import { Models, Fetching, TestResult, modelWords, useModels } from './Models';
import { BeforeAfter, Reset, TuneCard, Usual, tuneWords } from './Begin';
import { Mascot } from './Mascot';
import { Folded, PlayerBar } from './PlayerBar';
import { Shares } from './Shares';
import { toldOf } from './core/shares';
import { Measure, Trend, Verdict } from './Scores';
import { PICTURES } from './lessons/pictures';
import { Practice } from './Practice';
import { SPEEDS, SPEED_NAMES, useSim } from './useSim';
import { peek, setStored } from './store';
import { useKept } from './useKept';
import { useJourney } from './useJourney';
import { useTrainingSounds } from './useTrainingSounds';
import { useWay } from './useWay';
import { EasyStatus, EasyWatch, easyWords } from './EasyWatch';
import { POINTS } from './core/journey';
import { ReadPage, Side } from './ReadAloud';
import { scoreWords, sentences, settingWords, testWords } from './core/pageWords';
import { watchFor } from './classes';

const said = (setting, value, settings) => (setting.options ? setting.options[value].name : setting.show ? setting.show(value, settings) : String(value));

function LessonSettings({ lesson, t, c, onStart, models, onCompare }) {
  const names = Object.fromEntries(lesson.settings.map((s) => [s.key, s.name]));
  const [draft, setDraft] = useKept(`design.${lesson.key}`, t.settings), shown = useRef(t.runId);
  useEffect(() => { if (shown.current !== t.runId) setDraft(t.settings); shown.current = t.runId; }, [t.runId]);
  return (
    <View style={styles.block}>
      <ReadPage c={c} style={{ paddingHorizontal: 0, paddingTop: 0, marginBottom: 8 }} text={() => sentences(tuneWords(models, names), settingWords(lesson.settings.map((s) => ({ name: s.name, value: said(s, draft[s.key], draft), help: s.help }))))} />
      <TuneCard models={models} names={names} onCompare={onCompare} c={c} />
      {lesson.settings.map((s) => (
        <View key={s.key} style={{ marginBottom: 14 }}>
          {s.options ? (
            <>
              <Heading c={c}>{s.name}</Heading>
              {s.help && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{s.help}</Text>}
              <View style={{ marginBottom: -20 }}><Choices options={s.options} value={draft[s.key]} onChange={(v) => setDraft((d) => ({ ...d, [s.key]: v }))} c={c} /></View>
              {draft[s.key] !== lesson.defaults[s.key] && <View style={{ marginTop: 24 }}><Usual now={draft[s.key]} usual={lesson.defaults[s.key]} text={said(s, lesson.defaults[s.key], lesson.defaults)} c={c} /></View>}
            </>
          ) : (
            <>
              <View style={styles.between}>
                <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{s.name}</Text>
                <Text style={{ color: c.ink, fontSize: 16 }}>{said(s, draft[s.key], draft)}</Text>
              </View>
              <Slider c={c} label={s.name} text={said(s, draft[s.key], draft)} count={s.values.length} value={s.values.indexOf(draft[s.key])} onChange={(i) => setDraft((d) => ({ ...d, [s.key]: s.values[i] }))} />
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{s.help}</Text>
              <Usual now={draft[s.key]} usual={lesson.defaults[s.key]} text={said(s, lesson.defaults[s.key], lesson.defaults)} c={c} />
            </>
          )}
        </View>
      ))}
      <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
        <Button c={c} main title="Start with these" onPress={() => onStart(draft)} />
        {!lesson.noLuck && <Button c={c} title="Same, new luck" onPress={() => onStart(draft, t.seed + 1)} />}
      </View>
      <Reset draft={draft} standard={lesson.defaults} onPress={() => setDraft(lesson.defaults)} c={c} />
      {!lesson.noLuck && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>"New luck" draws different random numbers: new starting weights{lesson.freshData ? ' and new examples' : ''}. A good setting works whatever the luck.</Text>}
      {lesson.credit && <Text style={{ color: c.soft, fontSize: 13, lineHeight: 18, marginTop: 24 }}>{lesson.credit}</Text>}
    </View>
  );
}

// Lessons whose own picture is still clear when it is small. It stands below the model then, and otherwise under Watch.
const SMALL = ['boundary', 'flowers', 'diffusion', 'gan', 'tree', 'chess', 'maze'];
// What the colours of the lines mean.
function Legend({ view, c }) {
  if (!view.wires || !view.truth) return null;
  return <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 12 }}>In the drawing: thick lines are large weights, <Text style={{ color: PLUS, fontWeight: '800' }}>green-blue</Text> for plus and <Text style={{ color: MINUS, fontWeight: '800' }}>violet</Text> for minus. <Text style={{ color: BACK, fontWeight: '800' }}>Red</Text> is the error on its way back, <Text style={{ color: FRESH, fontWeight: '800' }}>green</Text> is what has just changed. At the lowest speed every correction is shown part by part.</Text>;
}

const afterWords = (lesson, t) => `After ${t.sim.steps} ${t.sim.steps === 1 ? lesson.stepName : `${lesson.stepName}s`}.`;
function LessonScores({ lesson, t, c, width }) {
  const now = t.marks[t.marks.length - 1], More = PICTURES[lesson.key].Scores;
  return (
    <View style={styles.block}>
      <Heading c={c}>How is it doing?</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{afterWords(lesson, t)}</Text>
      <Verdict verdict={lesson.diagnose(now, t.settings, t.sim)} c={c} />
      {lesson.measures.map((m) => (
        <View key={m.key}>
          <Measure name={m.name} value={m.format(now[m.key])} share={m.share(now[m.key])} colour={m.main ? c.best : c.accent} c={c}>{m.about}</Measure>
          {t.marks.length > 2 && <Trend values={t.marks.map((mark) => m.share(mark[m.key]))} top={Math.max(0.05, ...t.marks.map((mark) => Math.min(1, m.share(mark[m.key]))))} colour={m.main ? c.best : c.accent} at={t.marks.length - 1} c={c} />}
        </View>
      ))}
      {More && <More sim={t.sim} settings={t.settings} c={c} width={width} />}
    </View>
  );
}

export function TrainLesson({ lesson, c, width, height, room, bottom, active, onBack, jump }) {
  const way = useWay(), meeting = useMeeting(lesson.key), t = useSim(lesson, active, !way.easy, SEE[lesson.key]), { learned } = useJourney();
  const [tab, setTab, quizOver] = useLessonTab(lesson.key, jump);
  const over = t.done && t.sim.steps > 0 && t.opening === null, models = useModels(lesson.key, lesson.defaults, t.settings), run = { settings: t.settings, seed: t.seed, steps: t.sim.steps }, shape = () => shapeOf(t.marks, mainOf(lesson.key));
  const counted = useRef(0), kept = useRef(''); // a run that goes back and comes to its end again is the same one
  useEffect(() => {
    if (!over) return;
    if (counted.current !== t.runId) { counted.current = t.runId; learned(POINTS.training, lesson.key); }
    const id = JSON.stringify(run);
    if (!way.easy && kept.current !== id) { kept.current = id; models.save(t.sim, { ...run, shape: shape() }); }
  }, [over, t.runId, t.sim.steps]);
  const [design, setDesign] = useState('settings'), [folded, setFolded] = useKept('folded', false);
  useEffect(() => { if (tab === 'quiz' || (tab === 'test' && lesson.testName)) t.setPlaying(false); }, [tab]); // nothing runs behind the quiz or a game
  useTrainingSounds(t.playing, t.done && t.sim.steps > 0);
  const { Stage, Watch, Test } = PICTURES[lesson.key];
  // on its side the picture is smaller, so that what is said about it stays in view below it
  const size = Math.round(Math.max(150, Math.min(300, width - 32, height * (tab === 'ideas' ? 0.22 : room ? 0.27 : 0.33))));
  // a new start clears what the learner gave to the old model, where a lesson says so: `clears` names it (see useKept.js)
  const start = (settings, seed) => { if (lesson.clears) setStored('tries', { kept: { ...peek('tries').kept, [lesson.clears]: [] } }); t.start(settings, seed); };
  // who starts it with settings of their own is past the explanation of the model
  const begin = (settings, seed) => { start(settings, seed); meeting.done(); setTab('watch'); };
  // The kept models: in words, tried with a change, opened again, and side by side under Scores.
  const say = (key, settings) => { const s = lesson.settings.find((one) => one.key === key); return s ? [s.short || s.name, said(s, settings[key], settings)] : null; }, tested = over ? models.of(run) : null, [side, setSide] = useState('now');
  const tryIt = (settings, seed) => { begin(settings, seed); t.setPlaying(true); }, compare = () => { setSide('models'); setTab('scores'); };
  const reopen = (m) => { meeting.done(); setTab('watch'); t.open({ ...lesson.defaults, ...m.settings }, m.seed, m.steps); };
  const shared = { sim: t.sim, settings: t.settings, marks: t.marks, c, width, show: t.show };

  // He points at the start, watches while it trains, and at the end reacts to the result.
  const now = t.marks[t.marks.length - 1];
  const pose = t.playing ? 'look' : t.sim.steps === 0 ? 'point' : !t.done ? 'close' : lesson.diagnose(now, t.settings, t.sim).good ? 'cap' : 'think';

  // The model at work, with what it makes of it and how it gets better below. A model without such a view shows its own picture.
  const see = !way.easy && SEE[lesson.key], round = see && t.sim.slow && t.sim.round, view = see ? round || see(t.sim) : null, part = round ? t.sim.part : -1;
  const across = Math.min(width - 32, 460), high = Math.round(Math.max(130, size * 0.6)), low = room ? 60 : Math.round(Math.max(78, size * 0.46)), small = SMALL.includes(lesson.key), main = lesson.measures.find((m) => m.main);
  const stage = (folded && !way.easy && !room) ? null : <View style={{ paddingHorizontal: 16, paddingTop: 4 }}>{!view ? <Stage {...shared} size={size} plain={way.easy} slim={!!room} /> : (
    <View style={{ alignItems: 'center' }}>
      {!view.clusters && <AtWork view={view} sim={t.sim} part={part} turn={t.sim.steps} wide={across} high={high} c={c} />}
      {(!room || view.clusters) && <View style={{ width: across, flexDirection: 'row', gap: 14, marginTop: 8 }}>
        {view.clusters && <AtWork view={view} sim={t.sim} part={part} high={Math.min(high + low, Math.round(across * 0.62))} c={c} />}
        {small && <View style={{ width: low }}><Stage {...shared} size={low} bare /></View>}
        <Course marks={t.marks} measure={main} step={lesson.stepName} wide={view.clusters ? across - Math.min(high + low, Math.round(across * 0.62)) - 14 : small ? across - low - 14 : across} high={view.clusters ? Math.max(low, 96) : low} c={c} />
      </View>}
    </View>
  )}</View>;
  const good = lesson.diagnose(now, t.settings, t.sim).good;
  // What Pico says about the training now, and which part of a correction the learner has asked for last.
  const happens = round ? round.say[Math.min(part, round.say.length - 1)] : lesson.status(t.sim, t.settings), [asked, ask] = useState(0);
  const mood = t.playing ? 'learning' : t.sim.steps === 0 ? 'new' : !t.done ? 'paused' : good ? 'good' : 'bad';
  const status = way.easy ? <EasyStatus lesson={lesson.key} pose={pose} c={c} /> : (
    <View style={{ paddingHorizontal: 16, paddingTop: 6, flexDirection: 'row', gap: 10 }}>
      {(!folded || !!room) && <Mascot pose={pose} size={76} />}
      <Text accessibilityLiveRegion="polite" numberOfLines={width < 350 ? 5 : 4} style={{ flex: 1, color: c.ink, fontSize: width < 350 ? 13.5 : 15, lineHeight: width < 350 ? 16 : 20, height: 80 }}>{happens}</Text>
    </View>
  );
  const goes = t.playing ? 'Pause' : t.atStart ? (way.easy ? 'Go!' : lesson.go || 'Train') : t.done && !lesson.go ? 'Train more' : 'Go on';
  const transport = <PlayerBar c={c} fold={way.easy || room ? null : { folded, set: setFolded }}
    line={way.easy ? null : { at: t.sim.steps, far: t.far, of: lesson.most ? lesson.most(t.settings) : t.target, name: lesson.stepName, go: t.go }}
    speed={way.easy ? null : { at: t.speed, names: SPEED_NAMES, set: t.setSpeed }}
    restart={{ onPress: t.restart, disabled: t.atStart }} back={{ label: 'One step back', onPress: t.back, disabled: t.atStart }}
    main={t.sim.finished ? { title: lesson.noLuck ? 'Again' : 'Again, new luck', onPress: () => { start(t.settings, t.seed + 1); t.setPlaying(true); } } : { title: goes, onPress: () => t.setPlaying(!t.playing) }}
    next={{ label: t.parts ? 'Next part' : 'One step', disabled: !!t.sim.finished && !t.midway, onPress: () => { t.step(); if (t.parts) ask(asked + 1); } }} />;
  const tabs = [
    { key: 'ideas', label: 'Ideas', quiet: true, alone: illustrated(CONCEPTS[way.key(lesson.key)]), fill: true, render: () => (
      <Concepts lesson={lesson.key} jump={jump} c={c} active={active && tab === 'ideas'} onFinish={() => { setTab('watch'); t.setPlaying(!meeting.due); }} />
    ) },
    { key: 'watch', label: 'Watch', busy: t.playing, say: () => (way.easy ? sentences(watchFor(lesson.key), easyWords(mood)) : sentences(happens, lesson.watch)), follow: asked, next: () => happens, render: () => way.easy ? <EasyWatch t={t} c={c} state={mood} /> : (
      <View style={[styles.block, { paddingTop: 10 }]}>
        {t.opening !== null && <View style={{ marginHorizontal: -16, marginBottom: 14 }}><Fetching share={t.opening} c={c} /></View>}
        {over && !t.playing && <View style={{ marginHorizontal: -16, marginTop: -14, marginBottom: 16 }}>{tested && <TestResult models={models} m={tested} say={say} onTry={tryIt} onCompare={compare} c={c} />}<BeforeAfter key={`${t.runId}-${t.sim.steps}`} lesson={lesson.key} settings={t.settings} seed={t.seed} sim={t.sim} measure={[main.name, main.format(t.marks[0][main.key]), main.format(now[main.key])]} onTune={() => { setDesign('settings'); setTab('design'); }} c={c} /></View>}
        {(room ? !(view && view.clusters) : folded) && <View style={{ marginBottom: 14 }}><Course marks={t.marks} measure={main} step={lesson.stepName} wide={across} high={room ? 90 : 130} c={c} /></View>}
        {round && !t.midway && toldOf(t.sim) && <Shares told={toldOf(t.sim)} lesson={lesson.key} c={c} />}
        {Watch && <Watch {...shared} />}
        {view ? (!small || folded || !!room || !t.playing) && <View style={{ marginTop: 14 }}><Stage {...shared} size={Math.max(size, folded ? 260 : 200)} bare={false} /></View> : (folded || !!room) && <View style={{ marginTop: 14 }}><Stage {...shared} size={260} plain /></View>}
        <Folded title="What do I see here?" open={t.atStart} c={c}>
          <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21 }}>{lesson.watch}</Text>
          {view && <Legend view={view} c={c} />}
        </Folded>
      </View>
    ) },
    { key: 'scores', label: 'Scores', whole: side === 'models', say: () => (side === 'models' ? modelWords(models) : (scoreWords({ after: afterWords(lesson, t), verdict: lesson.diagnose(now, t.settings, t.sim), measures: lesson.measures.map((m) => ({ name: m.name, value: m.format(now[m.key]), about: m.about })) }))), render: () => (
      <>
        <Segments options={{ now: 'This training', models: 'My models' }} value={side} onChange={setSide} c={c} />
        <Side on={side === 'now'}><LessonScores lesson={lesson} t={t} c={c} width={width} /></Side>
        <Side on={side === 'models'}>{side === 'models' && <Models models={models} current={{ sim: t.sim, run, started: t.sim.steps > 0 && t.opening === null, shape: t.marks.length > 4 ? shape() : null }} say={say} onOpen={reopen} onTry={tryIt} c={c} />}</Side>
      </>
    ) },
    ...(Test ? [{ key: 'test', label: lesson.testName || 'Test', easy: !!lesson.testName, alone: !!lesson.testName, quiet: !!lesson.testName, say: testWords(lesson.key, 0) ? () => testWords(lesson.key, t.sim.steps) : undefined, render: () => <Test key={t.runId} {...shared} /> }] : []),
    { key: 'quiz', label: 'Quiz', quiet: true, alone: true, fill: true, render: () => <Practice lesson={lesson.key} c={c} active={active} onOver={quizOver} toIdeas={() => setTab('ideas')} toTrain={() => setTab('watch')} /> },
    { key: 'design', label: 'Design', render: () => (
      <>
        <Segments options={{ settings: 'Settings', why: 'Why this design' }} value={design} onChange={setDesign} c={c} />
        <Side on={design === 'settings'}><LessonSettings lesson={lesson} t={t} c={c} onStart={begin} models={models} onCompare={compare} /></Side>
        <Side on={design === 'why'}>
          <DesignNotes notes={lesson.notes} c={c} subject={`"${lesson.name}"`} onTry={(change) => { begin({ ...lesson.defaults, ...change }); t.setPlaying(true); }} />
        </Side>
      </>
    ) },
  ];
  return <LessonShell train={t.setPlaying} design={setDesign} lesson={lesson.key} direct={!!jump} room={room} c={c} width={width} height={height} bottom={bottom} title={way.title(lesson.key, lesson.name)} onBack={onBack} stage={stage} status={status} transport={transport} tabs={tabs} tab={tab} setTab={setTab} />;
}
