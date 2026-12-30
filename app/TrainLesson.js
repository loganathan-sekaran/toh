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
import { Mascot } from './Mascot';
import { Measure, Trend, Verdict } from './Scores';
import { PICTURES } from './lessons/pictures';
import { Practice } from './Practice';
import { SPEEDS, SPEED_NAMES, useSim } from './useSim';
import { peek, setStored } from './store';
import { useKept } from './useKept';
import { useJourney } from './useJourney';
import { useTrainingSounds } from './useTrainingSounds';
import { useWay } from './useWay';
import { EasyStatus, EasyWatch } from './EasyWatch';
import { POINTS } from './core/journey';

const said = (setting, value) => (setting.options ? setting.options[value].name : setting.show ? setting.show(value) : String(value));

function LessonSettings({ lesson, t, c, onStart }) {
  const [draft, setDraft] = useKept(`design.${lesson.key}`, t.settings), shown = useRef(t.runId);
  useEffect(() => { if (shown.current !== t.runId) setDraft(t.settings); shown.current = t.runId; }, [t.runId]);
  const main = lesson.measures.find((m) => m.main), now = t.marks[t.marks.length - 1];
  const runs = [...t.runs, ...(t.sim.steps > 0 ? [{ settings: t.settings, step: t.sim.steps, scores: now, current: true }] : [])];
  return (
    <View style={styles.block}>
      {lesson.settings.map((s) => (
        <View key={s.key} style={{ marginBottom: 14 }}>
          {s.options ? (
            <>
              <Heading c={c}>{s.name}</Heading>
              {s.help && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{s.help}</Text>}
              <View style={{ marginBottom: -20 }}><Choices options={s.options} value={draft[s.key]} onChange={(v) => setDraft((d) => ({ ...d, [s.key]: v }))} c={c} /></View>
            </>
          ) : (
            <>
              <View style={styles.between}>
                <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{s.name}</Text>
                <Text style={{ color: c.ink, fontSize: 16 }}>{said(s, draft[s.key])}</Text>
              </View>
              <Slider c={c} label={s.name} text={said(s, draft[s.key])} count={s.values.length} value={s.values.indexOf(draft[s.key])} onChange={(i) => setDraft((d) => ({ ...d, [s.key]: s.values[i] }))} />
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{s.help}</Text>
            </>
          )}
        </View>
      ))}
      <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
        <Button c={c} main title="Start with these" onPress={() => onStart(draft)} />
        {!lesson.noLuck && <Button c={c} title="Same, new luck" onPress={() => onStart(draft, t.seed + 1)} />}
      </View>
      {!lesson.noLuck && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>"New luck" draws different random numbers: new starting weights{lesson.freshData ? ' and new examples' : ''}. A good setting works whatever the luck.</Text>}
      {runs.length > 0 && (
        <View style={{ marginTop: 22 }}>
          <Heading c={c}>Your runs</Heading>
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{main.name}. {main.better === 'low' ? 'Lower' : 'Higher'} is better.</Text>
          {runs.map((r, i) => (
            <View key={i} style={{ marginTop: 10 }}>
              <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20 }}>
                <Text style={{ fontWeight: '800' }}>{main.format(r.scores[main.key])}</Text> {r.current ? 'this run so far' : `run ${i + 1}`}, after {r.step} {r.step === 1 ? lesson.stepName : `${lesson.stepName}s`}
              </Text>
              <View style={{ height: 10, borderRadius: 5, backgroundColor: c.panel, marginVertical: 4 }}>
                <View style={{ height: 10, borderRadius: 5, backgroundColor: r.current ? c.best : c.accent, width: `${Math.max(1, 100 * Math.min(1, main.share(r.scores[main.key])))}%` }} />
              </View>
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{lesson.settings.map((s) => `${s.short || s.name}: ${said(s, r.settings[s.key])}`).join('. ')}.</Text>
            </View>
          ))}
        </View>
      )}
      {lesson.credit && <Text style={{ color: c.soft, fontSize: 13, lineHeight: 18, marginTop: 24 }}>{lesson.credit}</Text>}
    </View>
  );
}

function LessonScores({ lesson, t, c, width }) {
  const now = t.marks[t.marks.length - 1], More = PICTURES[lesson.key].Scores;
  return (
    <View style={styles.block}>
      <Heading c={c}>How is it doing?</Heading>
      <Text style={[styles.body, { color: c.soft }]}>After {t.sim.steps} {t.sim.steps === 1 ? lesson.stepName : `${lesson.stepName}s`}.</Text>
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
  const way = useWay(), meeting = useMeeting(lesson.key), t = useSim(lesson, active, !way.easy), { learned } = useJourney();
  const [tab, setTab, quizOver] = useLessonTab(lesson.key, jump);
  useEffect(() => { if (t.done) learned(POINTS.training, lesson.key); }, [t.done, t.runId]);
  const [design, setDesign] = useState('settings');
  useEffect(() => { if (tab === 'quiz' || (tab === 'test' && lesson.testName)) t.setPlaying(false); }, [tab]); // nothing runs behind the quiz or a game
  useTrainingSounds(t.playing, t.done && t.sim.steps > 0);
  const { Stage, Watch, Test } = PICTURES[lesson.key];
  // on its side the picture is smaller, so that what is said about it stays in view below it
  const size = Math.round(Math.max(150, Math.min(300, width - 32, height * (tab === 'ideas' ? 0.22 : room ? 0.27 : 0.33))));
  // a new start clears what the learner gave to the old model, where a lesson says so: `clears` names it (see useKept.js)
  const start = (settings, seed) => { if (lesson.clears) setStored('tries', { kept: { ...peek('tries').kept, [lesson.clears]: [] } }); t.start(settings, seed); };
  // who starts it with settings of their own is past the explanation of the model
  const begin = (settings, seed) => { start(settings, seed); meeting.done(); setTab('watch'); };
  const shared = { sim: t.sim, settings: t.settings, marks: t.marks, c, width, show: t.show };

  // He points at the start, watches while it trains, and at the end reacts to the result.
  const now = t.marks[t.marks.length - 1];
  const pose = t.playing ? 'look' : t.sim.steps === 0 ? 'point' : !t.done ? 'close' : lesson.diagnose(now, t.settings, t.sim).good ? 'cap' : 'think';

  const stage = <View style={{ paddingHorizontal: 16, paddingTop: 4 }}><Stage {...shared} size={size} plain={way.easy} /></View>;
  const good = lesson.diagnose(now, t.settings, t.sim).good;
  const status = way.easy ? <EasyStatus lesson={lesson.key} pose={pose} c={c} /> : (
    <View style={{ paddingHorizontal: 16, paddingTop: 6, flexDirection: 'row', gap: 10 }}>
      <Mascot pose={pose} size={76} />
      <Text accessibilityLiveRegion="polite" numberOfLines={width < 350 ? 5 : 4} style={{ flex: 1, color: c.ink, fontSize: width < 350 ? 13.5 : 15, lineHeight: width < 350 ? 16 : 20, height: 80 }}>{lesson.status(t.sim, t.settings)}</Text>
    </View>
  );
  const transport = (
    <View style={[styles.buttons, { paddingHorizontal: 16, marginTop: 8 }]}>
      {t.sim.finished
        ? <Button c={c} main grow title={lesson.noLuck ? 'Again' : 'Again, new luck'} onPress={() => { start(t.settings, t.seed + 1); t.setPlaying(true); }} />
        : <Button c={c} main grow title={t.playing ? 'Pause' : t.sim.steps === 0 ? (way.easy ? 'Go!' : lesson.go || 'Train') : t.done && !lesson.go ? 'Train more' : 'Go on'} onPress={() => t.setPlaying(!t.playing)} />}
      <Button c={c} grow title={t.parts ? 'Next part ›' : 'One step'} disabled={!!t.sim.finished} onPress={t.step} />
    </View>
  );
  const tabs = [
    { key: 'ideas', label: 'Ideas', quiet: true, alone: illustrated(CONCEPTS[way.key(lesson.key)]), fill: true, render: () => (
      <Concepts lesson={lesson.key} jump={jump} c={c} active={active && tab === 'ideas'} onFinish={() => { setTab('watch'); t.setPlaying(!meeting.due); }} />
    ) },
    { key: 'watch', label: 'Watch', render: () => way.easy ? <EasyWatch t={t} c={c} state={t.playing ? 'learning' : t.sim.steps === 0 ? 'new' : !t.done ? 'paused' : good ? 'good' : 'bad'} /> : (
      <View style={[styles.block, { paddingTop: 10 }]}>
        <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21 }}>{lesson.watch}</Text>
        <View style={[styles.between, { marginTop: 12 }]}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Speed</Text>
          <Text style={{ color: c.ink, fontSize: 16 }}>{SPEED_NAMES[t.speed]}</Text>
        </View>
        <Slider c={c} label="Speed" text={SPEED_NAMES[t.speed]} value={t.speed} count={SPEEDS.length} onChange={t.setSpeed} />
        {Watch && <Watch {...shared} />}
      </View>
    ) },
    { key: 'scores', label: 'Scores', render: () => <LessonScores lesson={lesson} t={t} c={c} width={width} /> },
    ...(Test ? [{ key: 'test', label: lesson.testName || 'Test', easy: !!lesson.testName, alone: !!lesson.testName, quiet: !!lesson.testName, render: () => <Test key={t.runId} {...shared} /> }] : []),
    { key: 'quiz', label: 'Quiz', quiet: true, alone: true, fill: true, render: () => <Practice lesson={lesson.key} c={c} active={active} onOver={quizOver} toIdeas={() => setTab('ideas')} /> },
    { key: 'design', label: 'Design', render: () => (
      <>
        <Segments options={{ settings: 'Settings', why: 'Why this design' }} value={design} onChange={setDesign} c={c} />
        <View style={{ display: design === 'settings' ? 'flex' : 'none' }}><LessonSettings lesson={lesson} t={t} c={c} onStart={begin} /></View>
        <View style={{ display: design === 'why' ? 'flex' : 'none' }}>
          <DesignNotes notes={lesson.notes} c={c} subject={`"${lesson.name}"`} onTry={(change) => { begin({ ...lesson.defaults, ...change }); t.setPlaying(true); }} />
        </View>
      </>
    ) },
  ];
  return <LessonShell train={t.setPlaying} lesson={lesson.key} direct={!!jump} room={room} c={c} width={width} height={height} bottom={bottom} title={way.title(lesson.key, lesson.name)} onBack={onBack} stage={stage} status={status} transport={transport} tabs={tabs} tab={tab} setTab={setTab} />;
}
