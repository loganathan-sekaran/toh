// Lesson: a model learns to read handwritten digits, and you watch what it looks at.
import { useLessonTab } from './useLessonTab';
import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { PanResponder, Text, View } from 'react-native';
import { MODELS } from './core/digits';
import { DEFAULTS, MOVED, SPEEDS, UNSEEN, useDigits } from './useDigits';
import { Button, Choices, Heading, Segments, Slider, percent, styles } from './ui';
import { DigitScores, digitScoreWords } from './Scores';
import { DesignNotes } from './DesignNotes';
import { LessonShell } from './Shell';
import { useMeeting } from './Meet';
import { AtWork, Course } from './AtWork';
import { Mascot } from './Mascot';
import { lengthSettings } from './core/length';
import { Folded, PlayerBar } from './PlayerBar';
import { Shares } from './Shares';
import { useKept } from './useKept';
import { ReadPage, Side } from './ReadAloud';
import { sentences, settingWords } from './core/pageWords';
import { watchFor } from './classes';
import { useJourney } from './useJourney';
import { shapeOf } from './core/advice';
import { Models, Fetching, TestResult, modelWords, useModels } from './Models';
import { BeforeAfter, Reset, TuneCard, Usual, tuneWords } from './Begin';
import { useTrainingSounds } from './useTrainingSounds';
import { useWay } from './useWay';
import { EasyStatus, EasyWatch, easyWords } from './EasyWatch';
import { POINTS } from './core/journey';
import { Concepts } from './Concepts';
import { CONCEPTS } from './concepts';
import { illustrated } from './scenes';
import { Practice } from './Practice';
import { DESIGN_NOTES } from './design-notes';
import VALUES from './setting-values';

const ORANGE = '#ef8a2b';
const SPEED_NAMES = ['1 a second', '2 a second', '5 a second', '15 a second', '50 a second', '200 a second'];
const SETTINGS = [
  { key: 'rate', name: 'Learning rate', values: VALUES.digits.rate,
    help: 'How big each correction is. Too small is slow. Too big and it overshoots.' },
  { key: 'examples', name: 'Pictures to learn from', values: VALUES.digits.examples,
    help: 'How many different labelled pictures it gets. With few, it can learn them by heart and still fail on new ones.' },
  ...lengthSettings('digits', 600, 'correction').settings,
];

const saidOf = (s, settings) => (s.show ? s.show(settings[s.key], settings) : String(settings[s.key]));

// A square grid of cells. Plain: brighter = more. Signed: teal above zero, orange below.
// Weights are changed in place while training, so a grid is redrawn when its `version` changes.
const Cells = memo(({ values, offset = 0, side, size, c, signed, scale = 1, ring }) => (
  <View style={{ width: size, height: size, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden', borderWidth: ring ? 2 : 0, borderColor: c.ink }}>
    {Array.from({ length: side }, (_, i) => (
      <View key={i} style={{ flex: 1, flexDirection: 'row' }}>
        {Array.from({ length: side }, (_, j) => {
          const v = values[offset + i * side + j] / scale;
          return <View key={j} style={{ flex: 1, backgroundColor: signed && v < 0 ? ORANGE : (signed ? c.accent : c.ink), opacity: Math.min(1, Math.abs(v)) }} />;
        })}
      </View>
    ))}
  </View>
), (a, b) => a.version !== undefined && a.version === b.version && a.size === b.size && a.c === b.c && a.ring === b.ring);

const largest = (values) => { let m = 1e-6; for (const v of values) m = Math.max(m, Math.abs(v)); return m; };

// The ten possible answers as bars. `before` shows where each bar stood a moment ago.
function Answers({ p, before, label, says, c }) {
  return (
    <View style={{ flex: 1, justifyContent: 'space-between' }}>
      {Array.from(p, (v, digit) => {
        const isAnswer = digit === says, isTruth = digit === label;
        return (
          <View key={digit} style={{ flexDirection: 'row', alignItems: 'center', height: 17 }}>
            <Text style={{ width: 16, fontSize: 14, lineHeight: 17, color: c.ink, fontWeight: isAnswer || isTruth ? '800' : '400' }}>{digit}</Text>
            <View style={{ flex: 1, height: 11, borderRadius: 5, backgroundColor: c.panel }}>
              <View style={{ height: 11, borderRadius: 5, width: `${Math.max(2, v * 100)}%`,
                backgroundColor: isTruth ? c.best : isAnswer ? c.circles : c.accent, opacity: isAnswer || isTruth ? 1 : 0.5 }} />
              {before && <View style={{ position: 'absolute', left: `${before[digit] * 100}%`, top: -2, width: 2, height: 15, backgroundColor: c.ink }} />}
            </View>
          </View>
        );
      })}
    </View>
  );
}

// What the model looked at on the way to its answer, in words: a title, and what stands above each of its pictures.
function insideWords({ model, example, settings }) {
  const { out } = example;
  if (settings.model === 'conv') return ['Inside the network', `Its ${model.F} filters. Each is a 3x3 pattern that it slides over the picture. Teal means "ink here helps", orange means "ink here counts against". They start random and take shape as it learns.`,
    'Where each filter found its pattern in this picture. Darker is a stronger match.', `Each map shrunk to its strongest spots (pooling). These ${model.F * 9} numbers decide the answer.`];
  if (settings.model === 'dense') return ['Inside the network', `Its ${model.H} hidden units. Each one is a full-size stencil laid over the whole picture: teal where ink helps, orange where it counts against. A ring marks the units that respond to this picture.`];
  return ['Inside its memory', out.match ? `It has kept ${model.kept.length.toLocaleString()} pictures. This is the one most like the picture above, and it is labelled ${out.match.label}. That label is its answer.` : 'It has not kept any pictures yet, so it can only guess.'];
}
function Inside({ view, c, width }) {
  const { model, example, settings } = view, { out } = example, inner = width - 32, [title, ...lines] = insideWords(view);
  if (settings.model === 'conv') {
    const F = model.F, tile = Math.floor((inner - 6 * (F - 1)) / F), scale = largest(model.kernel), most = largest(out.maps);
    const row = (render) => <View style={{ flexDirection: 'row', gap: 6, marginTop: 6 }}>{Array.from({ length: F }, (_, f) => <View key={f}>{render(f)}</View>)}</View>;
    return (
      <View style={styles.block}>
        <Heading c={c}>{title}</Heading>
        <Text style={[styles.body, { color: c.soft }]}>
          {lines[0]}
        </Text>
        {row((f) => <Cells values={model.kernel} offset={f * 9} side={3} size={tile} c={c} signed scale={scale} version={view.version} />)}
        <Text style={[styles.body, { color: c.soft, marginTop: 12 }]}>{lines[1]}</Text>
        {row((f) => <Cells values={out.maps} offset={f * 36} side={6} size={tile} c={c} scale={most} />)}
        <Text style={[styles.body, { color: c.soft, marginTop: 12 }]}>
          {lines[2]}
        </Text>
        {row((f) => <Cells values={out.pooled} offset={f * 9} side={3} size={tile} c={c} scale={most} />)}
      </View>
    );
  }
  if (settings.model === 'dense') {
    const H = model.H, perRow = 6, tile = Math.floor((inner - 6 * (perRow - 1)) / perRow), scale = largest(model.w1), most = largest(out.hidden);
    // w1 is stored pixel by pixel, so gather one unit's 64 weights into a picture.
    const stencil = (j) => Float32Array.from({ length: 64 }, (_, i) => model.w1[i * H + j]);
    const responds = Array.from({ length: H }, (_, j) => out.hidden[j] > 0.25 * most);
    return (
      <View style={styles.block}>
        <Heading c={c}>{title}</Heading>
        <Text style={[styles.body, { color: c.soft }]}>
          {lines[0]}
        </Text>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginTop: 8 }}>
          {Array.from({ length: H }, (_, j) => <Cells key={j} values={stencil(j)} side={8} size={tile} c={c} signed scale={scale} ring={responds[j]} version={view.version} />)}
        </View>
      </View>
    );
  }
  return (
    <View style={styles.block}>
      <Heading c={c}>{title}</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        {lines[0]}
      </Text>
      {out.match && <View style={{ marginTop: 8 }}><Cells values={out.match.x} side={8} size={120} c={c} /></View>}
    </View>
  );
}

// Marks over the course of training, as two rows of bars.
function Progress({ view, c }) {
  const { marks, at } = view, gap = marks.length > 100 ? 0 : 1;
  const row = (key, color) => (
    <View style={{ flexDirection: 'row', alignItems: 'flex-end', height: 54, gap, marginTop: 4 }}>
      {marks.map((m, i) => <View key={i} style={{ flex: 1, maxWidth: 10, height: Math.max(2, m[key] * 54), backgroundColor: color, opacity: i === at ? 1 : 0.45 }} />)}
    </View>
  );
  const now = marks[at];
  return (
    <View style={styles.block}>
      <Heading c={c}>How well it reads</Heading>
      <View style={[styles.between, { marginTop: 8 }]}>
        <Text style={{ color: c.ink, fontSize: 16 }}>{UNSEEN.length} pictures it has never seen</Text>
        <Text style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>{percent(now.unseen)}</Text>
      </View>
      {row('unseen', c.best)}
      <View style={[styles.between, { marginTop: 12 }]}>
        <Text style={{ color: c.ink, fontSize: 16 }}>The same pictures moved one pixel right</Text>
        <Text style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>{percent(now.moved)}</Text>
      </View>
      {row('moved', ORANGE)}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>
        Each bar is a mark taken during training. Guessing would score 10%. It now keeps {now.size.toLocaleString()} numbers.
      </Text>
    </View>
  );
}

// An 8x8 pad to draw a digit with a finger.
export function Pad({ c, paint, size }) {
  const cells = useRef(new Float32Array(64)), latest = useRef(paint);
  latest.current = paint;
  const [, redraw] = useState(0);
  const responder = useMemo(() => {
    const ink = (e) => {
      const { locationX, locationY } = e.nativeEvent, j = Math.floor(locationX / size * 8), i = Math.floor(locationY / size * 8);
      if (i < 0 || i > 7 || j < 0 || j > 7) return;
      cells.current[i * 8 + j] = 1;
      // a soft edge around the stroke, like the scanned digits have
      for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) if (a >= 0 && a < 8 && b >= 0 && b < 8) cells.current[a * 8 + b] = Math.max(cells.current[a * 8 + b], 0.45);
      latest.current(Float32Array.from(cells.current));
      redraw((n) => n + 1);
    };
    return PanResponder.create({ onStartShouldSetPanResponder: () => true, onMoveShouldSetPanResponder: () => true,
      onPanResponderTerminationRequest: () => false, onPanResponderGrant: ink, onPanResponderMove: ink });
  }, [size]);
  return (
    <View style={{ flexDirection: 'row', gap: 12, alignItems: 'flex-end', marginTop: 10 }}>
      <View {...responder.panHandlers} accessible accessibilityLabel="Drawing pad, 8 by 8" style={{ touchAction: 'none', cursor: 'crosshair' }}>
        <View pointerEvents="none"><Cells values={Float32Array.from(cells.current)} side={8} size={size} c={c} /></View>
      </View>
      <Button c={c} title="Clear" onPress={() => { cells.current.fill(0); latest.current(new Float32Array(64)); redraw((n) => n + 1); }} />
    </View>
  );
}

const COPIES = 'When on, each training picture is nudged by up to a pixel in a random direction before it is shown. This is called data augmentation.';
const NAMES = { model: 'Model', moved: 'Moved copies' };
const sayOf = (key, settings) => { const s = SETTINGS.find((one) => one.key === key); return s ? [s.name, saidOf(s, settings)] : [NAMES[key], key === 'model' ? MODELS[settings.model].name : settings.moved ? 'on' : 'off']; };

function Settings({ t, c, models, onCompare }) {
  const [draft, setDraft] = useKept('design.digits', t.view.settings), shown = useRef(t.view.runId);
  // A run started elsewhere (a "try it" button) shows its settings here too.
  useEffect(() => { if (shown.current !== t.view.runId) setDraft(t.view.settings); shown.current = t.view.runId; }, [t.view.runId]);
  return (
    <View style={styles.block}>
      <ReadPage c={c} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => sentences(tuneWords(models), `The model: ${MODELS[draft.model].name}`, settingWords([...SETTINGS.map((s) => ({ name: s.name, value: saidOf(s, draft), help: s.help })), { name: 'Moved copies', value: draft.moved ? 'on' : 'off', help: COPIES }]))} />
      <TuneCard models={models} onCompare={onCompare} c={c} />
      <Heading c={c}>Choose the model</Heading>
      <Choices options={MODELS} value={draft.model} onChange={(model) => setDraft((d) => ({ ...d, model }))} c={c} />
      <Heading c={c}>Change how it learns</Heading>
      {SETTINGS.map((s) => (
        <View key={s.key} style={{ marginTop: 18 }}>
          <View style={styles.between}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{s.name}</Text>
            <Text style={{ color: c.ink, fontSize: 16 }}>{saidOf(s, draft)}</Text>
          </View>
          <Slider c={c} label={s.name} text={saidOf(s, draft)} count={s.values.length} value={s.values.indexOf(draft[s.key])}
            onChange={(i) => setDraft((d) => ({ ...d, [s.key]: s.values[i] }))} />
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{s.help}</Text>
          <Usual now={draft[s.key]} usual={DEFAULTS[s.key]} text={saidOf(s, DEFAULTS)} c={c} />
        </View>
      ))}
      <View style={{ marginTop: 18 }}>
        <Button c={c} title={draft.moved ? 'Moved copies: on' : 'Moved copies: off'} onPress={() => setDraft((d) => ({ ...d, moved: !d.moved }))} />
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>
          {COPIES}
        </Text>
      </View>
      <View style={[styles.buttons, { marginTop: 20 }]}>
        <Button c={c} main grow title="Train from scratch" onPress={() => t.start(draft)} />
      </View>
      <Reset draft={draft} standard={DEFAULTS} onPress={() => setDraft(DEFAULTS)} c={c} />
    </View>
  );
}

const UNSEEN_READ = { key: 'unseen', name: 'Pictures it has never seen, read rightly', better: 'high', format: percent, share: (v) => v };
const KINDS = { training: 'A training picture', unseen: 'Not seen in training', moved: 'Moved to the right', drawn: 'Your drawing' };

function verdict({ example, taught, settings, notice }) {
  if (notice) return notice;
  const { label, says, kind } = example;
  if (taught) {
    return settings.model === 'nearest' ? 'It has now kept this picture.' : 'One correction made from this picture alone. The black lines show where each bar stood before.';
  }
  if (label === null) return `It reads your drawing as ${says}.`;
  const start = kind === 'training' && example.asked ? 'Before being corrected it said' : 'It says';
  return says === label ? `${start} ${says}. Correct.` : `${start} ${says}, but this is a ${label}.`;
}

const TRYING = 'Put a picture in front of it and see what it answers above. "Teach it this one" makes a single correction from that picture, so you can watch one step of learning.';
const DRAWING = 'Fill most of the pad. The training digits are thick and reach nearly to the edges, so a small or thin drawing is something new to it.';
export function DigitsLesson({ c, width, height, room, bottom, active, onBack, jump }) {
  const way = useWay(), t = useDigits(active, !way.easy), { view } = t, { learned } = useJourney(), meeting = useMeeting('digits'), finished = !!view && view.done;
  const [tab, setTab, quizOver] = useLessonTab('digits', jump);
  const models = useModels('digits', DEFAULTS, view ? view.settings : DEFAULTS), over = finished && t.opening === null, [side, setSide] = useState('now');
  const run = view && { settings: view.settings, seed: 1, steps: view.step }, shape = () => shapeOf(view.marks, UNSEEN_READ), kept = useRef(''), counted = useRef(0); // as in TrainLesson.js
  useEffect(() => {
    if (!over) return;
    if (counted.current !== view.runId) { counted.current = view.runId; learned(POINTS.training, 'digits'); }
    const id = JSON.stringify(run);
    if (!way.easy && kept.current !== id) { kept.current = id; models.save(view, { ...run, shape: shape() }); }
  }, [over, view && view.runId, view && view.step]);
  useTrainingSounds(t.playing, finished);
  const [design, setDesign] = useState('settings'), [folded, setFolded] = useKept('folded', false), [asked, ask] = useState(0); // `asked`: how often a single step was asked for
  useEffect(() => { if (tab === 'quiz') t.setPlaying(false); }, [tab]); // no training behind the quiz
  if (!view) return <View style={{ flex: 1 }} />;
  const watch = () => { meeting.done(); setTab('watch'); };
  const tested = over ? models.of(run) : null, tryIt = (settings) => { t.start(settings); watch(); t.setPlaying(true); }, compare = () => { setSide('models'); setTab('scores'); }, reopen = (m) => { watch(); t.open({ ...DEFAULTS, ...m.settings }, m.seed, m.steps); };
  const { example } = view, picture = Math.round(Math.max(96, Math.min(160, width * 0.38, height * 0.2)));
  const right = example.label === null || example.says === example.label;

  // Under Watch the network itself is shown at work. The other parts ask it about a picture, and show that one with the ten answers.
  const work = tab === 'watch' ? view.atWork : null, across = Math.min(width - 32, 460), said = !work ? null : work.part >= 0 ? work.view.say[Math.min(work.part, work.view.say.length - 1)] : work.view.live;
  const stage = folded && !way.easy && !room && tab === 'watch' ? null : work ? (
    <View style={{ paddingHorizontal: 16, paddingTop: 4, alignItems: 'center' }}>
      <AtWork view={work.view} sim={{ steps: view.step, slow: work.part >= 0 }} part={work.part} turn={view.step} wide={across} high={Math.round(Math.max(130, Math.min(170, height * 0.2)))} c={c} />
      {!room && <View style={{ width: across, marginTop: 8 }}><Course marks={view.marks} measure={UNSEEN_READ} wide={across} high={Math.round(Math.max(70, Math.min(120, height * 0.12)))} c={c} /></View>}
    </View>
  ) : (
    <View style={{ backgroundColor: c.board, paddingHorizontal: 16, paddingVertical: 12, flexDirection: 'row', gap: 14 }}>
      <View>
        <View style={{ backgroundColor: '#ffffff', borderRadius: 6, padding: 4 }}>
          <Cells values={example.x} side={8} size={picture} c={{ ...c, panel: '#ffffff', ink: '#12282c' }} />
        </View>
        <Text numberOfLines={1} style={{ color: c.onBoard, fontSize: 13, fontWeight: '700', marginTop: 4, width: picture + 8 }}>{KINDS[example.kind]}</Text>
      </View>
      <View style={{ flex: 1, backgroundColor: c.page, borderRadius: 8, padding: 8, minHeight: 186 }}>
        <Answers p={example.out.p} before={view.taught && view.taught.before} label={example.label} says={example.says} c={c} />
      </View>
    </View>
  );

  const status = way.easy ? <EasyStatus lesson="digits" pose={t.playing ? 'look' : view.step === 0 ? 'point' : right ? 'idea' : 'oops'} c={c} /> : (
    <View style={{ paddingHorizontal: 16, paddingTop: 8 }}>
      {!work && <View style={styles.between}>
        <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{MODELS[view.settings.model].name}</Text>
        <Text style={{ color: c.soft, fontSize: 14 }}>
          {`${view.step} corrections so far`}
        </Text>
      </View>}
      <View style={{ flexDirection: 'row', gap: 10, marginTop: 4 }}>
        <Mascot pose={t.playing ? 'look' : view.step === 0 ? 'point' : right ? 'idea' : 'oops'} size={68} />
        <Text accessibilityLiveRegion="polite" numberOfLines={said ? 4 : 3} style={{ flex: 1, color: right || said ? c.ink : c.circles, fontSize: 15, lineHeight: 20, height: said ? 80 : 68, fontWeight: right || said ? '400' : '700' }}>
          {said || verdict(view)}
        </Text>
      </View>
    </View>
  );

  const transport = <PlayerBar c={c} fold={way.easy || room ? null : { folded, set: setFolded }}
    line={way.easy ? null : { at: view.step, far: view.far, of: view.target, name: 'correction', go: t.go }}
    speed={way.easy ? null : { at: t.speed, names: SPEED_NAMES, set: t.setSpeed }}
    restart={{ onPress: t.restart, disabled: view.atStart }} back={{ label: 'One step back', onPress: t.back, disabled: view.atStart }}
    main={{ title: t.playing ? 'Pause' : view.done ? 'Train more' : work && work.part >= 0 ? 'Go on' : 'Train', onPress: () => t.setPlaying(!t.playing) }}
    next={{ label: view.atWork ? 'Next part' : 'One step', onPress: () => { t.stepOnce(); if (view.atWork) ask(asked + 1); } }} />;

  const mood = t.playing ? 'learning' : view.step === 0 ? 'new' : view.done ? 'good' : 'paused', happens = said || verdict(view);
  const corrects = `Each correction uses ${view.settings.batch} training pictures: it answers, compares with the labels, and adjusts. ${work ? 'The same picture is followed from the first correction to the last.' : `One of the ${view.settings.batch} is shown above.`}`;
  const tabs = [
    { key: 'ideas', label: 'Ideas', quiet: true, alone: illustrated(CONCEPTS[way.key('digits')]), fill: true, render: () => (
      <Concepts lesson="digits" jump={jump} c={c} active={active && tab === 'ideas'} onFinish={() => { setTab('watch'); t.setPlaying(!meeting.due); }} />
    ) },
    { key: 'watch', label: 'Watch', busy: t.playing, say: () => (way.easy ? sentences(watchFor('digits'), easyWords(mood)) : sentences(happens, corrects)), follow: asked, next: () => happens, render: () => way.easy ? <EasyWatch t={{ speed: t.speed, setSpeed: t.setSpeed, names: SPEED_NAMES, count: SPEEDS.length }} c={c} state={mood} /> : (
      <>
        {t.opening !== null && <Fetching share={t.opening} c={c} />}
        {tested && !t.playing && <TestResult models={models} m={tested} say={sayOf} onTry={tryIt} onCompare={compare} c={c} />}
        {over && !t.playing && !view.lookingBack && <BeforeAfter key={`${view.runId}-${view.step}`} lesson="digits" settings={view.settings} seed={1} sim={view} measure={[UNSEEN_READ.name, percent(view.marks[0].unseen), percent(view.marks[view.marks.length - 1].unseen)]} onTune={() => { setDesign('settings'); setTab('design'); }} c={c} />}
        {work && work.part === work.view.say.length - 1 && view.model.told && <View style={styles.block}><Shares told={view.model.told} lesson="digits" c={c} /></View>}
        <Progress view={view} c={c} />
        <View style={[styles.block, { paddingTop: 10 }]}><Folded title="What do I see here?" open={view.atStart} c={c}><Text style={{ color: c.ink, fontSize: 15, lineHeight: 21 }}>{corrects}</Text></Folded></View>
      </>
    ) },
    { key: 'inside', label: 'Inside', say: () => sentences(insideWords(view)), render: () => <Inside view={view} c={c} width={width} /> },
    { key: 'scores', label: 'Scores', whole: side === 'models', say: () => (side === 'models' ? modelWords(models) : digitScoreWords(view)), render: () => (
      <>
        <Segments options={{ now: 'This training', models: 'My models' }} value={side} onChange={setSide} c={c} />
        <Side on={side === 'now'}><DigitScores view={view} c={c} width={width} /></Side>
        <Side on={side === 'models'}>{side === 'models' && <Models models={models} current={{ sim: view, run, started: view.step > 0 && t.opening === null, shape: view.marks.length > 4 ? shape() : null }} say={sayOf} onOpen={reopen} onTry={tryIt} c={c} />}</Side>
      </>
    ) },
    { key: 'test', label: 'Test', say: () => sentences('Test it yourself', TRYING, verdict(view), 'Or draw your own', DRAWING), render: () => (
      <View style={styles.block}>
        <Heading c={c}>Test it yourself</Heading>
        <Text style={[styles.body, { color: c.soft }]}>
          {TRYING}
        </Text>
        <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
          <Button c={c} title="New picture" onPress={t.nextUnseen} />
          <Button c={c} title="Show a mistake" onPress={t.showMistake} />
          <Button c={c} title="Move it a pixel" onPress={t.nudge} />
          <Button c={c} main title="Teach it this one" disabled={example.label === null} onPress={t.teach} />
        </View>
        {view.taught && view.taught.wasUnseen && (
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>
            It has now learned from a picture that was held back, so the score on unseen pictures is slightly flattered from here on.
          </Text>
        )}
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 16 }}>Or draw your own</Text>
        <Pad c={c} paint={t.paint} size={Math.min(176, width - 140)} />
        {example.kind === 'drawn' && (
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 8 }}>
            It reads your drawing as {example.says}, {Math.round(example.out.p[example.says] * 100)}% sure.
          </Text>
        )}
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>
          {DRAWING}
        </Text>
      </View>
    ) },
    { key: 'quiz', label: 'Quiz', quiet: true, alone: true, fill: true, render: () => <Practice lesson="digits" c={c} active={active} onOver={quizOver} toIdeas={() => setTab('ideas')} toTrain={() => setTab('watch')} /> },
    { key: 'design', label: 'Design', render: () => (
      <>
        <Segments options={{ settings: 'Settings', why: 'Why this design' }} value={design} onChange={setDesign} c={c} />
        <Side on={design === 'why'}>
          <DesignNotes notes={DESIGN_NOTES.digits} c={c} subject="the digits lesson" onTry={(change) => { t.start({ ...DEFAULTS, ...change }); watch(); }} />
        </Side>
        <Side on={design === 'settings'}>
          <Settings t={{ ...t, start: (...a) => { t.start(...a); watch(); } }} c={c} models={models} onCompare={compare} />
          <Text style={{ color: c.soft, fontSize: 13, lineHeight: 18, paddingHorizontal: 16, marginTop: 24 }}>
            Digit pictures: Optical Recognition of Handwritten Digits (E. Alpaydin, C. Kaynak), UCI Machine Learning Repository, CC BY 4.0.
          </Text>
        </Side>
      </>
    ) },
  ];
  return <LessonShell train={t.setPlaying} design={setDesign} lesson="digits" direct={!!jump} room={room} c={c} width={width} height={height} bottom={bottom} title={way.title('digits', 'Handwritten digits')} onBack={onBack} stage={stage} status={status} transport={transport} tabs={tabs} tab={tab} setTab={setTab} />;
}
