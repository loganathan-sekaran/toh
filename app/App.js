import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { BackHandler, Platform, Pressable, StyleSheet, Text, View, useWindowDimensions } from 'react-native';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import * as SplashScreen from 'expo-splash-screen';
import { BOARDS } from './boards';
import { GAMES } from './games';
import { MODELS } from './core/models';
import { DEFAULTS, SPEEDS, useTrainer } from './useTrainer';
import { Button, Choices, Heading, Segments, Slider, percent, styles, useTheme } from './ui';
import { PuzzleScores, puzzleScoreWords } from './Scores';
import { DigitsLesson } from './DigitsLesson';
import { LessonShell, OpenLesson, wideRoom } from './Shell';
import { useMeeting } from './Meet';
import { AtWork } from './AtWork';
import { seePuzzle } from './core/atwork';
import { PLAIN } from './path';
import { Home } from './Home';
import { Lab } from './Lab';
import { TrainLesson } from './TrainLesson';
import { BY_KEY } from './lessons';
import { Settings as AppSettings } from './Settings';
import { loadStore, removeProfile, useStored } from './store';
import { useKept } from './useKept';
import { ReadPage, Side } from './ReadAloud';
import { sentences, settingWords } from './core/pageWords';
import { useJourney } from './useJourney';
import { useTrainingSounds } from './useTrainingSounds';
import { sound } from './sounds';
import { POINTS } from './core/journey';
import { useLessonTab } from './useLessonTab';
import { DriveSync } from './driveSync';
import { Progress } from './Progress';
import { Celebrate } from './Celebrate';
import { Concepts } from './Concepts';
import { CONCEPTS } from './concepts';
import { illustrated } from './scenes';
import { Mascot, askCalm } from './Mascot';
import { PlayerBar } from './PlayerBar';
import { Opening, Page } from './Motion';
import { DailyMix } from './DailyMix';
import { Practice } from './Practice';
import { DesignNotes } from './DesignNotes';
import { DESIGN_NOTES } from './design-notes';
import { EasyStatus, EasyWatch, easyWords } from './EasyWatch';
import { Profiles } from './Profiles';
import { Themes } from './Themes';
import { Welcome } from './Welcome';
import { stageOf } from './classes/stages';
import { Tour } from './Tour';
import { LabTab } from './LabTab';
import { hasLab } from './labs';
import { due } from './core/tour';
import { Certificate } from './Certificate';
import { canSpeak } from './narrator';
import { useAwake } from './useAwake';
import { NavigationBar } from 'expo-navigation-bar';
import { canTurn, useTurn } from './useTurn';
import { useWay } from './useWay';
import { baseOf, gradeOf, watchFor } from './classes';
import VALUES from './setting-values';
import { Models, Fetching, TestResult, modelWords, useModels } from './Models';
import { BeforeAfter, Reset, TuneCard, Usual, tuneWords } from './Begin';

// The still picture shown by the phone while the app loads stays until the opening is drawn.
SplashScreen.preventAutoHideAsync().catch(() => {});
const hideSplash = () => { SplashScreen.hideAsync().catch(() => {}); };

const OUTCOMES = {
  best: 'Solved in the fewest moves', long: 'Solved, but took extra moves',
  slips: 'Solved, with illegal tries on the way', circles: 'Failed: went in circles',
};
const SPEED_NAMES = ['Very slow', 'Slow', 'Steady', 'Quick', 'Fast', 'Very fast', 'Blur'];
const SETTINGS = [
  { key: 'rate', name: 'Learning rate', values: VALUES.puzzles.rate,
    help: 'How big a correction the network makes each time it studies. Too small is slow. Too big makes it jump around.' },
  { key: 'curiosity', name: 'Curiosity (exploration)', values: VALUES.puzzles.curiosity,
    help: 'How often practice picks a random move, not the most promising one.', percent: true },
  { key: 'practiceMoves', name: 'Practice moves after a failure', values: VALUES.puzzles.practiceMoves,
    help: 'How much trial and error it gets before trying again.' },
  { key: 'notes', name: 'Network memory', values: VALUES.puzzles.notes,
    help: 'Note reader only. How many different notes it can hold while reading a position. Too few and there is no room for the rule.' },
  { key: 'studySteps', name: 'Corrections in each study', values: VALUES.puzzles.studySteps,
    help: 'How long the network studies its notebook after a failure. It trains until it has learned the puzzle, so this takes the place of the epochs.' },
  { key: 'batch', name: 'Batch size', values: VALUES.puzzles.batch,
    help: 'How many positions are averaged for one correction. Few make it restless, many make it steady.' },
];
const show = (s, v) => (s.percent ? `${Math.round(v * 100)}%` : String(v));

const STAGES = { attempt: 'Try', practice: 'Practise', study: 'Study' };

function whatHappened(view) {
  const { last, outcome, size, kind, round, step } = view, game = GAMES[view.game];
  if (view.ended && view.gaveUp) return `Stopped after ${view.gaveUp.attempts} attempts without getting past ${game.sizeLabel(view.gaveUp.reached)}. Try other settings in Design.`;
  if (view.ended) return `Finished. ${game.allDone}`;
  if (kind === 'study') {
    return ['Study time. The board shows a position it has practised.', 'Comparing its own choice with what practice showed.',
      ...(MODELS[view.model].study === 'memory'
        ? ['Writing the answers from practice into its memory.', 'Memory updated. Next: try again.']
        : ['Tracing the blame backwards. This is backpropagation.', 'Weights corrected. Next: try again.'])][step];
  }
  if (outcome) {
    if (view.test || round.mastered) return `${OUTCOMES[outcome]}.`;
    if (round.shaken) return `${OUTCOMES[outcome]}. Stuck for a while, so it will loosen its habits and start afresh.`;
    if (outcome === 'best') return 'Solved in the fewest moves, but still unsure from other positions. Next: practise, then study.';
    return `${OUTCOMES[outcome]}. Next: practise, then study.`;
  }
  if (!last) {
    if (kind === 'practice') return 'Practice: trial and error from mixed-up positions. Every move costs 1.';
    return view.test ? 'Starting from a mixed-up position.' : `Trying ${game.sizeLabel(size)} from the start, with no help.`;
  }
  const cost = kind === 'practice' ? ' Cost 1.' : '';
  if (last.next) return `${game.moved(last)}${cost}${last.finished ? ' Solved, so nothing more to pay.' : ''}`;
  return `${game.refused(last)}${cost}`;
}

const CHANGED = '#ef8a2b';

// The network drawn as it reads one position: a column of notes per disc, then the moves.
// Teal brightness is how strongly it leans to each note. The ring is the note it settles on.
// With `blame`, orange shows how much each note is held responsible for a wrong move.
function Diagram({ e, size, K, c, width, blame, wanted, game }) {
  const A = game.puzzle.moves.length, inner = width - 32, movesW = Math.max(66, game.moveWidth + 12), colW = (inner - movesW) / size;
  const dot = Math.max(5, Math.min(12, Math.floor(200 / K))), top = 40;
  // Tall enough for the notes, and for a readable row per move.
  const tall = Math.max(K * dot, A * 28), rowH = tall / A;
  const y = (note) => top + note * dot + dot / 2;
  const lines = [];
  if (e) {
    for (let i = 1; i <= size; i++) {
      const to = i < size ? [colW * (i + 0.5), y(e.notes[i + 1])] : [inner - movesW + 6, top + (e.move + 0.5) * rowH];
      const from = [colW * (i - 0.5), y(e.notes[i])];
      const dx = to[0] - from[0], dy = to[1] - from[1], length = Math.hypot(dx, dy);
      lines.push(<View key={i} style={{ position: 'absolute', left: (from[0] + to[0]) / 2 - length / 2, top: (from[1] + to[1]) / 2 - 1,
        width: length, height: 2, backgroundColor: c.ink, opacity: 0.55, transform: [{ rotate: `${Math.atan2(dy, dx)}rad` }] }} />);
    }
  }
  return (
    <View style={{ height: top + tall + 8, marginTop: 10 }}>
      {Array.from({ length: size }, (_, i) => (
        <View key={i} style={{ position: 'absolute', left: colW * i, width: colW, alignItems: 'center' }}>
          <Text numberOfLines={1} adjustsFontSizeToFit style={{ color: c.ink, fontSize: colW < 58 ? 11 : 13, lineHeight: 16, fontWeight: '700' }}>{game.itemName(i, size)}</Text>
          <Text numberOfLines={1} style={{ color: c.soft, fontSize: 13, lineHeight: 16 }}>{e ? game.symbolNames[e.position[i]] : ' '}</Text>
          <View style={{ marginTop: top - 36 }}>
            {Array.from({ length: K }, (_, n) => (
              <View key={n} style={{ width: Math.min(colW - 6, 26), height: dot - 1, marginBottom: 1, borderRadius: 3, backgroundColor: c.panel }}>
                <View style={[StyleSheet.absoluteFill, { borderRadius: 3, backgroundColor: c.accent, opacity: e ? Math.sqrt(e.glow.notes[i][n]) : 0 }]} />
                {blame && <View style={[StyleSheet.absoluteFill, { borderRadius: 3, backgroundColor: CHANGED, opacity: Math.sqrt(blame.notes[i][n]) }]} />}
                {e && e.notes[i + 1] === n && <View style={[StyleSheet.absoluteFill, { borderRadius: 3, borderWidth: 1.5, borderColor: c.ink }]} />}
              </View>
            ))}
          </View>
        </View>
      ))}
      <View style={{ position: 'absolute', left: inner - movesW, width: movesW, top: 0 }}>
        <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', height: top - 4, textAlign: 'right' }}>Move</Text>
        {game.puzzle.moves.map((_, m) => {
          const chosen = e && e.move === m, bad = chosen && (!e.next || (wanted !== undefined && wanted !== m));
          const mark = wanted === m ? c.best : chosen ? (bad ? c.circles : c.ink) : 'transparent';
          return (
            <View key={m} style={{ height: rowH, paddingLeft: 8, paddingVertical: 1 }}>
              <View style={{ flex: 1, justifyContent: 'center', borderRadius: 5, borderWidth: 2, borderColor: mark, paddingHorizontal: 4,
                backgroundColor: chosen ? c.panel : 'transparent' }}>
                <Text numberOfLines={1} style={{ color: bad ? c.circles : c.ink, fontSize: 13, fontWeight: chosen ? '800' : '400' }}>{game.moveName(m)}</Text>
                <View style={{ height: 4, borderRadius: 2, backgroundColor: bad ? c.circles : c.accent, width: e ? `${Math.max(4, e.glow.moves[m] * 100)}%` : 0 }} />
              </View>
            </View>
          );
        })}
      </View>
      <View pointerEvents="none" style={StyleSheet.absoluteFill}>{lines}</View>
    </View>
  );
}

const readingWords = (view) => `${GAMES[view.game].reading} Each column is its memory after one of them: ${view.notes} possible notes, and the brighter a note glows the more it leans that way. The ringed note is the one it settles on. The last note picks the move: the bar under each move shows how strongly, and the boxed one is its choice.`;
function Inside({ view, c, width }) {
  const e = view.last && view.last.glow ? view.last : null, game = GAMES[view.game];
  return (
    <View style={styles.block}>
      <Heading c={c}>Inside the network</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        {readingWords(view)}
      </Text>
      <Diagram e={e} size={view.size} K={view.notes} c={c} width={width} game={game} />
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>
        {game.topRow} {e ? '' : 'Waiting for the next move.'}
        {e && !e.next ? 'Its favourite move was refused, so it will try the next brightest.' : ''}
      </Text>
    </View>
  );
}

const cellStyle = (p, d, c) => ({ flex: 1, backgroundColor: d > 0.03 ? CHANGED : c.accent, opacity: d > 0.03 ? Math.min(1, 0.4 + d * 1.5) : p });

// One table of weights as a grid of cells. Brighter = stronger. Orange = just corrected.
const Grid = memo(({ now, was, offset, rows, cols, c, width, height }) => (
  <View style={{ width, height, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
    {Array.from({ length: rows }, (_, i) => (
      <View key={i} style={{ flex: 1, flexDirection: 'row' }}>
        {Array.from({ length: cols }, (_, j) => {
          const p = now[offset + i * cols + j];
          return <View key={j} style={cellStyle(p, was ? Math.abs(p - was[offset + i * cols + j]) : 0, c)} />;
        })}
      </View>
    ))}
  </View>
));

// The answer table is stored note by note. Drawn here with moves as rows.
const AnswerGrid = memo(({ now, was, K, A, c, width }) => (
  <View style={{ width, height: A * 14, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
    {Array.from({ length: A }, (_, m) => (
      <View key={m} style={{ flex: 1, flexDirection: 'row' }}>
        {Array.from({ length: K }, (_, n) => <View key={n} style={cellStyle(now[n * A + m], was ? Math.abs(now[n * A + m] - was[n * A + m]) : 0, c)} />)}
      </View>
    ))}
  </View>
));

// Everything the network has learned so far: its weights, shown as probabilities.
// With `was`, the cells that changed are orange. With `e`, boxes mark the cells in use.
function Weights({ now, was, e, K, c, width, children, title, game }) {
  const S = game.symbolNames.length, A = game.puzzle.moves.length;
  const inner = width - 32, w = Math.min(150, Math.floor((inner - 8 * (S - 1)) / S)), cell = w / K, answerCell = inner / K;
  return (
    <View style={styles.block}>
      <Heading c={c}>{title}</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{children}</Text>
      <View style={{ flexDirection: 'row', gap: 8, marginTop: 10 }}>
        {game.symbolNames.map((name, s) => (
          <View key={name}>
            <Text style={{ color: c.ink, fontSize: 13, lineHeight: 16, fontWeight: '700', marginBottom: 3 }}>{game.tableTitle(s)}</Text>
            <Grid now={now.change} was={was && was.change} offset={s * K * K} rows={K} cols={K} c={c} width={w} height={w} />
            {e && e.position.map((peg, i) => peg === s && (
              <View key={i} pointerEvents="none" style={{ position: 'absolute', left: e.notes[i + 1] * cell - 2, top: 19 + e.notes[i] * cell - 2,
                width: cell + 4, height: cell + 4, borderWidth: 2, borderColor: c.ink, borderRadius: 3 }} />
            ))}
          </View>
        ))}
      </View>
      <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', marginTop: 12, marginBottom: 3 }}>Which move each final note picks (one column per note)</Text>
      <View>
        <AnswerGrid now={now.answer} was={was && was.answer} K={K} A={A} c={c} width={inner} />
        {e && <View pointerEvents="none" style={{ position: 'absolute', left: e.notes[e.notes.length - 1] * answerCell - 2, top: e.move * 14 - 2,
          width: answerCell + 4, height: 18, borderWidth: 2, borderColor: c.ink, borderRadius: 3 }} />}
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Rows from the top: {game.puzzle.moves.map((_, m) => game.moveName(m)).join(', ')}.</Text>
    </View>
  );
}

// Practice: the reward for the move just tried, and what the notebook now says about
// the position it was tried from.
function Notebook({ view, c }) {
  const e = view.last, game = GAMES[view.game];
  const worst = e ? Math.max(1, ...Array.from(e.ratings, (v, m) => (e.tried[m] ? -v : 0))) : 1;
  const top = e ? Math.max(...Array.from(e.ratings).filter((_, m) => e.tried[m])) : 0;
  return (
    <View style={styles.block}>
      <Heading c={c}>Learning from reward</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        Every move costs 1. For each position its notebook holds a guess of how many moves each choice needs to finish, and after
        every try it rewrites one line. The Ideas tab explains this (Q-learning).
      </Text>
      {e && (
        <View style={{ marginTop: 12 }}>
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>
            Its notebook page for the position it just moved from
          </Text>
          {game.puzzle.moves.map((_, m) => {
            const tried = e.tried[m], n = Math.round(-e.ratings[m]), just = e.move === m;
            return (
              <View key={m} style={{ flexDirection: 'row', alignItems: 'center', minHeight: 30, marginTop: 4, borderRadius: 6,
                backgroundColor: just ? c.panel : 'transparent', paddingHorizontal: 6 }}>
                <Text style={{ color: c.ink, fontSize: 14, width: game.moveWidth, fontWeight: just ? '800' : '400' }}>{game.moveName(m)}</Text>
                <View style={{ flex: 1, height: 12 }}>
                  {tried && <View style={{ height: 12, borderRadius: 6, width: `${Math.max(4, n / worst * 100)}%`,
                    backgroundColor: e.ratings[m] === top ? c.best : c.accent, opacity: e.ratings[m] === top ? 1 : 0.45 }} />}
                </View>
                <Text style={{ color: just ? c.ink : c.soft, fontSize: 14, marginLeft: 8, fontWeight: just ? '700' : '400' }}>
                  {!tried ? 'not tried yet' : `${just ? `${e.was === null ? 'new' : Math.round(-e.was)} → ` : ''}${n} ${n === 1 ? 'move' : 'moves'}`}
                </Text>
              </View>
            );
          })}
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>
            Shorter is better. Green is what it now believes is the best move here. The highlighted line is the one it just rewrote.
          </Text>
        </View>
      )}
    </View>
  );
}

// Study: the network is corrected towards what practice showed, by backpropagation.
function Study({ view, c, width }) {
  const { round, step, notes: K } = view, { study } = round, x = study.example;
  const e = x && x.glow ? { ...x, next: true } : null, game = GAMES[view.game], moveName = game.moveName;
  return (
    <>
      <View style={styles.block}>
        <Heading c={c}>Learning from the mistake</Heading>
        <Text style={[styles.body, { color: c.soft }]}>
          Practice has settled the best move for {study.known} of the {study.met} positions it has met.
          The model, using only what it has stored, picked that move in {study.rightBefore} of them.
          {x ? ' The board shows one it got wrong.' : ' It already agrees on all of them, so this session only makes it more certain.'}
        </Text>
        {x && step >= 1 && (
          <>
            <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22, marginTop: 12 }}>
              The model picked <Text style={{ fontWeight: '800', color: c.circles }}>{moveName(x.move)}</Text>.
              Practice says <Text style={{ fontWeight: '800', color: c.best }}>{moveName(x.wanted)}</Text> finishes sooner{e ? ' (green outline)' : ''}.
            </Text>
            {e && <Diagram e={e} size={x.position.length} K={K} c={c} width={width} wanted={x.wanted} blame={step >= 2 ? x.blame : null} game={game} />}
          </>
        )}
        {x && !e && step >= 2 && (
          <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22, marginTop: 10 }}>
            {MODELS[view.model].study === 'memory'
              ? 'It writes the right moves into its memory for the positions it goes over in this session. Positions it has not studied stay unknown.'
              : 'Backpropagation nudges its weights towards the right move, as for the note reader. This model has no picture yet.'}
          </Text>
        )}
        {!round.after && step >= 3 && (
          <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22, marginTop: 10 }}>
            It now picks the best move in {study.rightAfter} of {study.known} positions.
            {x ? ` On the one above it now picks ${moveName(x.moveAfter)}, which is ${x.fixed ? 'right' : 'still wrong, so it will take more rounds'}.` : ''}
          </Text>
        )}
        {e && step >= 2 && (
          <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22 }}>
            Backpropagation: the error at the move is traced backwards, one step of reading at a time. Orange shows which notes are most to
            blame. The connections that led to those notes are weakened, and the ones leading towards the right move are strengthened.
          </Text>
        )}
      </View>
      {step >= 3 && round.after && (
        <Weights now={round.after} was={round.before} K={K} c={c} width={width} title="What changed" game={game}>
          Orange marks the connections that changed noticeably in this study session (40 small corrections over many positions).
          {round.shaken ? ' It had been stuck for a while, so its weights were first shaken loose, and it is relearning from the notebook.' : ''}
          The network now picks the best move in {study.rightAfter} of {study.known} positions.
          {x ? ` On the one above it now picks ${moveName(x.moveAfter)}, which is ${x.fixed ? 'right' : 'still wrong, so it will take more rounds'}.` : ''}
        </Weights>
      )}
    </>
  );
}

const History = memo(({ history, c, replay, game }) => {
  const sizes = game.sizes.filter((s) => history.some((h) => h.size === s));
  return (
    <View style={styles.block}>
      <Heading c={c}>Every attempt so far</Heading>
      <Text style={[styles.body, { color: c.soft }]}>Tap an attempt to watch it again.</Text>
      {sizes.map((s) => (
        <View key={s} style={[styles.row, { borderColor: c.line }]}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', width: 78, paddingTop: 10 }}>{game.rowLabel(s)}</Text>
          <View style={styles.attempts}>
            {history.filter((h) => h.size === s).map((h) => (
              <Pressable key={h.attempt} onPress={() => replay(h)} accessibilityRole="button"
                accessibilityLabel={`Attempt ${h.attempt}: ${OUTCOMES[h.outcome]}, ${h.moves} moves`}
                style={({ pressed }) => [styles.attempt, { backgroundColor: c[h.outcome], opacity: pressed ? 0.7 : 1 }]}>
                <Text style={{ color: c.page, fontSize: 14, fontWeight: '700' }}>{h.outcome === 'circles' ? '✕' : h.moves}</Text>
              </Pressable>
            ))}
          </View>
        </View>
      ))}
      <View style={styles.key}>
        {Object.entries(OUTCOMES).map(([k, text]) => (
          <View key={k} style={styles.keyItem}>
            <View style={{ width: 14, height: 14, borderRadius: 4, backgroundColor: c[k], marginRight: 7 }} />
            <Text style={{ color: c.soft, fontSize: 14 }}>{text}</Text>
          </View>
        ))}
      </View>
    </View>
  );
}, (a, b) => a.history === b.history && a.c === b.c && a.game === b.game);

function Finished({ done, c, model, game }) {
  const untouched = game.sizes.filter((s) => !done.practisedSizes.includes(s));
  const size = done.far !== null ? game.far : game.bigger, score = done.far !== null ? done.far : done.bigger;
  const effort = `${done.attempts} attempts and ${done.practised.toLocaleString()} practice moves`;
  if (score === null) { // nothing bigger to mark it on
    return (
      <View style={[styles.finished, { backgroundColor: c.panel }]}>
        <Text style={{ color: c.ink, fontSize: 34, fontWeight: '800' }}>{done.attempts} attempts</Text>
        <Text style={[styles.body, { color: c.ink }]}>and {done.practised.toLocaleString()} practice moves for the {MODELS[model].name.toLowerCase()} to learn it.</Text>
        <Text style={[styles.body, { color: c.soft }]}>
          {game.bigger === null
            ? 'This puzzle has one fixed size, so there is nothing bigger to test it on. Here a model that simply memorises does well. Train each model and compare.'
            : 'This model cannot take in a bigger puzzle than it was built for, so it has no mark on a new size.'}
        </Text>
      </View>
    );
  }
  return (
    <View style={[styles.finished, { backgroundColor: c.panel }]}>
      <Text style={{ color: c.ink, fontSize: 34, fontWeight: '800' }}>{percent(score)}</Text>
      <Text style={[styles.body, { color: c.ink }]}>
        best moves chosen in 500 random positions with {game.sizeLabel(size)}, a size it never saw.
      </Text>
      <Text style={[styles.body, { color: c.soft }]}>
        The {MODELS[model].name.toLowerCase()} took {effort}.
        {untouched.length > 0 && ` It never practised ${game.sizesText(untouched)}.${model === 'reader' ? ' The rule it found on smaller puzzles simply worked.' : ''}`}
      </Text>
    </View>
  );
}

// A fresh mixed-up position at any moment, to see how far the model's knowledge reaches.
function TestIt({ c, tryScrambled, game }) {
  return (
    <View style={styles.block}>
      <Heading c={c}>Is it a rule or a memory? Test it</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        {TESTING} {game.testNote}
      </Text>
      <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
        {game.testSizes.map((n) => <Button key={n} c={c} main title={game.testLabel(n)} onPress={() => tryScrambled(n)} />)}
      </View>
    </View>
  );
}

// Shown in place of the pictures for models that have no picture yet.
function AboutModel({ model, c }) {
  return (
    <View style={styles.block}>
      <Heading c={c}>The model: {MODELS[model].name.toLowerCase()}</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{MODELS[model].about}</Text>
    </View>
  );
}

const sayOf = (key, settings) => { const s = SETTINGS.find((one) => one.key === key); return s ? [s.name, show(s, settings[key])] : key === 'model' ? ['Model', MODELS[settings.model].name] : null; };
function Settings({ t, c, models, onCompare }) {
  const standard = { ...DEFAULTS, game: t.view.game };
  const [draft, setDraft] = useKept(`design.${t.view.game}`, t.view.settings), shown = useRef(t.view.runId);
  // A run started elsewhere (a "try it" button) shows its settings here too.
  useEffect(() => { if (shown.current !== t.view.runId) setDraft(t.view.settings); shown.current = t.view.runId; }, [t.view.runId]);
  return (
    <View style={styles.block}>
      <ReadPage c={c} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => sentences(tuneWords(models), `The model: ${MODELS[draft.model].name}`, MODELS[draft.model].about, settingWords(SETTINGS.map((s) => ({ name: s.name, value: show(s, draft[s.key]), help: s.help }))))} />
      <TuneCard models={models} onCompare={onCompare} c={c} />
      <Heading c={c}>Choose the model</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        All three are taught in exactly the same way. Train each one, test it on mixed-up positions, and compare the runs below.
      </Text>
      <Choices options={MODELS} value={draft.model} onChange={(model) => setDraft((d) => ({ ...d, model }))} c={c} />
      <Heading c={c}>Change how it learns</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        These are the hyperparameters: choices you make before training. Change one at a time, train again, and compare.
      </Text>
      {SETTINGS.map((s) => (
        <View key={s.key} style={{ marginTop: 18 }}>
          <View style={styles.between}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{s.name}</Text>
            <Text style={{ color: c.ink, fontSize: 16 }}>{show(s, draft[s.key])}</Text>
          </View>
          <Slider c={c} label={s.name} text={show(s, draft[s.key])} count={s.values.length} value={s.values.indexOf(draft[s.key])}
            onChange={(i) => setDraft((d) => ({ ...d, [s.key]: s.values[i] }))} />
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{s.help}</Text>
          <Usual now={draft[s.key]} usual={DEFAULTS[s.key]} text={show(s, DEFAULTS[s.key])} c={c} />
        </View>
      ))}
      <View style={[styles.buttons, { marginTop: 20 }]}>
        <Button c={c} main grow title="Train again" onPress={() => t.start(draft, t.seed)} />
        <Button c={c} grow title="New random start" onPress={() => t.start(draft, Math.floor(Math.random() * 1e6))} />
      </View>
      <Reset draft={draft} standard={standard} onPress={() => setDraft(standard)} c={c} />
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>
        Train again keeps the same random start, so any difference comes from your change. Luck matters too, so try a few random starts before you trust a result.
      </Text>
    </View>
  );
}

const ALONE = 'The model is playing alone, using only what it has learned so far. If it fails, it practises by trial and error (stage 2), then studies what practice showed (stage 3), and tries again. Open Inside to see what it is thinking on each move.';
const TESTING = 'Each tap mixes things up in a new way and lets it play, at any point in training.';
function PuzzleLesson({ c, width, height, room, bottom, active, lesson, onBack, jump }) {
  const t = useTrainer(lesson), { learned } = useJourney(), way = useWay(), meeting = useMeeting(lesson), finished = !!t.view && !!t.view.done;
  const [tab, setTab, quizOver] = useLessonTab(lesson, jump);
  const usual = useMemo(() => ({ ...DEFAULTS, game: lesson }), [lesson]), stopped = !!t.view && !!t.view.gaveUp, models = useModels(lesson, usual, t.view ? t.view.settings : usual), [side, setSide] = useState('now'), over = (finished || stopped) && t.opening === null;
  const run = t.view && { settings: t.view.settings, seed: t.seed, steps: 0 }; // it trains until it has learned the puzzle, so there is no length to keep
  useEffect(() => { if (finished && t.opening === null) learned(POINTS.training, lesson); }, [finished, t.opening]);
  useEffect(() => { if (over && !way.easy) models.save(t.trained(), run); }, [over, t.view && t.view.runId]);
  useTrainingSounds(t.playing, finished);
  const [design, setDesign] = useState('settings'), [asked, ask] = useState(0); // `asked`: how often a single step was asked for
  // Nothing runs while it cannot be seen: on another lesson, or behind the quiz.
  useEffect(() => { if (!active || tab === 'quiz') t.setPlaying(false); }, [active, tab]);
  // Under Watch the network, or the notebook, stands below the board, and the board is smaller. On a small phone the
  // row of sizes makes room as well, so that something of the panel below is left.
  const work = t.view && tab === 'watch' && !way.easy ? seePuzzle(t.view, GAMES[t.view.game]) : null;
  const boardHeight = Math.round(work && room ? 120 : work ? Math.max(height < 640 ? 100 : 120, Math.min(150, height * 0.155)) : Math.max(150, Math.min(300, height * (tab === 'ideas' ? 0.2 : 0.27))));
  // When the board changes height, the pieces are put in place, not flown there.
  const drawnAt = useRef(boardHeight), resized = drawnAt.current !== boardHeight;
  useEffect(() => { drawnAt.current = boardHeight; });
  const { view } = t;
  const game = view && GAMES[view.game], Board = view && BOARDS[view.game];
  if (!view) return <View style={{ flex: 1, backgroundColor: c.page }} />;
  // Anything that starts or replays a run brings the Watch panel back.
  const watch = () => { meeting.done(); setTab('watch'); };
  const actions = { ...t, start: (...a) => { t.start(...a); watch(); }, replay: (h) => { t.replay(h); watch(); }, tryScrambled: (n) => { t.tryScrambled(n); watch(); } };
  const tested = over ? models.of(run) : null, tryIt = (settings, seed) => { t.start(settings, seed); watch(); }, compare = () => { setSide('models'); setTab('scores'); }, reopen = (m) => { watch(); t.open({ ...usual, ...m.settings }, m.seed); };
  const ended = view.ended;
  const stages = view.test || view.round.mastered ? ['attempt'] : ['attempt', 'practice', 'study'];

  // on its side there is no room below the board, and it stands at the top of the panel
  const inside = work && <View style={{ alignItems: 'center', paddingTop: 6 }}><AtWork view={work} sim={{ steps: view.practised }} part={work.part} turn={`${view.runId}-${view.attempt}-${view.kind}-${view.step}`} wide={Math.min(width - 32, 460)} high={Math.round(Math.max(130, Math.min(170, height * 0.2)))} c={c} /></View>;
  const stage = (
    <View>
      {game.sizes.length > 1 && !(work && !room && height < 640) && (
        <View style={[styles.ladder, { marginTop: 0, marginBottom: 8, paddingHorizontal: 16 }]}>
          {game.sizes.map((s) => {
            const passed = t.history.some((h) => h.size === s && h.mastered), now = s === view.size;
            return (
              <View key={s} accessible accessibilityLabel={`${game.sizeLabel(s)} ${passed ? 'learned' : now ? 'in progress' : 'not started'}`}
                style={[styles.rung, { height: 26, backgroundColor: passed ? c.best : c.panel, borderColor: now ? c.ink : 'transparent' }]}>
                <Text style={{ color: passed ? c.page : c.ink, fontSize: 14, fontWeight: '700' }}>{s}</Text>
              </View>
            );
          })}
        </View>
      )}
      <Board view={resized ? { ...view, jump: true } : view} c={c} width={width} height={boardHeight} />
      {!room && inside}
    </View>
  );

  const status = way.easy ? <EasyStatus lesson={view.game} pose={t.playing ? 'look' : view.done ? 'cap' : view.gaveUp ? 'oops' : 'point'} c={c} /> : (
    <View style={{ paddingHorizontal: 16, paddingTop: 8 }}>
      <View style={styles.between}>
        <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>
          {view.test ? `Test from a mixed-up start${game.sizes.length > 1 ? `, ${game.sizeLabel(view.size)}` : ''}` : `Attempt ${view.attempt}`}
        </Text>
        <View style={{ flexDirection: 'row', gap: 4 }}>
          {stages.map((k, i) => (
            <View key={k} style={[styles.stage, { paddingHorizontal: 9, paddingVertical: 3, backgroundColor: k === view.kind ? c.accent : c.panel }]}>
              <Text style={{ color: k === view.kind ? c.onAccent : c.soft, fontSize: 13, fontWeight: '700' }}>{i + 1}. {STAGES[k]}</Text>
            </View>
          ))}
        </View>
      </View>
      <View style={{ flexDirection: 'row', gap: 10, marginTop: 4 }}>
        <Mascot pose={t.playing ? 'look' : view.done ? 'cap' : view.gaveUp ? 'oops' : view.kind === 'study' ? 'read' : 'point'} size={68} />
        <Text accessibilityLiveRegion="polite" numberOfLines={4} style={{ flex: 1, color: view.outcome ? c[view.outcome] : c.ink, fontSize: 15, lineHeight: 20, height: 72, fontWeight: view.outcome ? '700' : '400' }}>
          {whatHappened(view)}
        </Text>
      </View>
    </View>
  );

  const counts = view.kind === 'attempt' ? `${view.moves} ${view.moves === 1 ? 'move' : 'moves'} so far. The fewest possible is ${view.fewest}.`
    : view.kind === 'practice' ? `Practice move ${view.step} of ${view.steps}.` : `Study step ${view.step} of ${view.steps}.`;
  const transport = <PlayerBar c={c} note={way.easy ? null : counts} speed={way.easy ? null : { at: t.speed, names: SPEED_NAMES, set: t.setSpeed }}
    restart={{ onPress: () => t.start(view.settings, t.seed, false), disabled: view.atStart }}
    back={{ label: 'Back', disabled: view.atStart, onPress: t.back }} main={{ title: t.playing ? 'Pause' : 'Play', disabled: ended, onPress: () => t.setPlaying(!t.playing) }}
    next={{ label: 'Step', disabled: ended, onPress: () => { t.step(); ask(asked + 1); } }} skip={way.easy ? null : { label: 'Skip', disabled: ended, onPress: t.skip }} />;

  const mood = view.done ? 'good' : view.gaveUp ? 'bad' : t.playing ? 'learning' : view.atStart ? 'new' : 'paused';
  const follows = `This panel follows the model while it plays on its own. Right now it is ${view.kind === 'practice' ? 'practising' : 'studying'}, which is shown under Watch.`;
  const inWords = () => (view.kind !== 'attempt' ? sentences('Inside the model', follows) : view.model === 'reader' ? sentences('Inside the network', readingWords(view), game.topRow) : sentences(`The model: ${MODELS[view.model].name}`, MODELS[view.model].about));
  const tabs = [
    { key: 'ideas', label: 'Ideas', quiet: true, alone: illustrated(CONCEPTS[way.key(view.game)]), fill: true, render: () => (
      <Concepts lesson={view.game} jump={jump} c={c} active={active && tab === 'ideas'} onFinish={() => { setTab('watch'); t.setPlaying(!meeting.due); }} />
    ) },
    { key: 'watch', label: 'Watch', busy: t.playing, say: () => (way.easy ? sentences(watchFor(view.game), easyWords(mood)) : sentences(whatHappened(view), counts, view.kind === 'attempt' && !view.done ? ALONE : null)), follow: asked, next: () => whatHappened(view), render: () => way.easy ? <EasyWatch t={{ speed: t.speed, setSpeed: t.setSpeed, names: SPEED_NAMES, count: SPEEDS.length }} c={c} state={mood} /> : (
      <>
        {!!room && inside}
        <View style={[styles.block, { paddingTop: 10 }]}>
          <Pressable onPress={() => t.setShowPractice(!t.showPractice)} role="checkbox" aria-checked={t.showPractice} style={styles.check}>
            <View style={[styles.tick, { borderColor: c.accent, backgroundColor: t.showPractice ? c.accent : 'transparent' }]}>
              <Text style={{ color: c.onAccent, fontWeight: '800', fontSize: 15, lineHeight: 20 }}>{t.showPractice ? '✓' : ''}</Text>
            </View>
            <Text style={{ color: c.ink, fontSize: 16, flex: 1 }}>Show the practice moves (turn off to go faster)</Text>
          </Pressable>
        </View>
        {t.opening !== null && <Fetching share={t.opening} c={c} />}
        {tested && !t.playing && !view.test && <TestResult models={models} m={tested} say={sayOf} onTry={tryIt} onCompare={compare} c={c} />}
        {view.done && <Finished done={view.done} c={c} model={view.model} game={game} />}
        {view.done && t.opening === null && !t.playing && !view.test && <BeforeAfter key={view.runId} lesson={view.game} settings={view.settings} seed={t.seed} sim={t.trained()} onTune={() => { setDesign('settings'); setTab('design'); }} c={c} />}
        {view.kind === 'practice' && <Notebook view={view} c={c} />}
        {view.kind === 'study' && <Study view={view} c={c} width={width} />}
        {view.kind === 'attempt' && !view.done && (
          <View style={styles.block}>
            <Heading c={c}>{view.test ? 'A test' : 'Stage 1: try'}</Heading>
            <Text style={[styles.body, { color: c.soft }]}>{ALONE}</Text>
          </View>
        )}
      </>
    ) },
    { key: 'inside', label: 'Inside', say: inWords, render: () => (
      <>
        {view.kind !== 'attempt' && (
          <View style={styles.block}>
            <Heading c={c}>Inside the model</Heading>
            <Text style={[styles.body, { color: c.soft }]}>{follows}</Text>
          </View>
        )}
        {view.kind === 'attempt' && (view.model === 'reader' ? <Inside view={view} c={c} width={width} /> : <AboutModel model={view.model} c={c} />)}
        {view.kind === 'attempt' && view.round.before && (
          <Weights now={view.round.before} e={view.last && view.last.glow ? view.last : null} K={view.notes} c={c} width={width} title="What it knows so far" game={game}>
            These are its weights, one table for each place a piece can be. If the piece it is reading is there, each row (the note it
            holds) points to a column (the note it switches to). Boxes mark the connections used for the current move.
          </Weights>
        )}
      </>
    ) },
    { key: 'scores', label: 'Scores', whole: side === 'models', say: () => (side === 'models' ? modelWords(models) : puzzleScoreWords({ history: t.history, view, game })), render: () => (
      <>
        <Segments options={{ now: 'This training', models: 'My models' }} value={side} onChange={setSide} c={c} />
        <Side on={side === 'now'}><PuzzleScores history={t.history} view={view} c={c} game={game} /></Side>
        <Side on={side === 'models'}>{side === 'models' && <Models models={models} current={{ sim: t.trained(), run, started: over, shape: null }} say={sayOf} onOpen={reopen} onTry={tryIt} c={c} />}</Side>
      </>
    ) },
    { key: 'attempts', label: 'Tries', say: () => sentences('Every attempt so far', t.history.map((h) => `Attempt ${h.attempt}: ${OUTCOMES[h.outcome]}, ${h.moves} moves`).slice(-5), 'Tap an attempt to watch it again', 'Is it a rule or a memory? Test it', TESTING, game.testNote), render: () => (
      <>
        <History history={t.history} c={c} replay={actions.replay} game={game} />
        <TestIt c={c} tryScrambled={actions.tryScrambled} game={game} />
      </>
    ) },
    { key: 'quiz', label: 'Quiz', quiet: true, alone: true, fill: true, render: () => <Practice lesson={view.game} c={c} active={active} onOver={quizOver} toIdeas={() => setTab('ideas')} toTrain={() => setTab('watch')} /> },
    { key: 'design', label: 'Design', render: () => (
      <>
        <Segments options={{ settings: 'Settings', why: 'Why this design' }} value={design} onChange={setDesign} c={c} />
        {/* both stay alive, so sliders you have moved and the step you opened are kept */}
        <Side on={design === 'settings'}><Settings t={actions} c={c} models={models} onCompare={compare} /></Side>
        <Side on={design === 'why'}>
          <DesignNotes key={view.game} notes={DESIGN_NOTES[view.game]} c={c} subject={game.name === 'Tower of Hanoi' ? 'the Tower of Hanoi learner' : `the ${game.name.toLowerCase()}`}
            onTry={(change) => actions.start({ ...DEFAULTS, game: view.game, ...change }, t.seed)} />
        </Side>
      </>
    ) },
  ];
  return <LessonShell train={t.setPlaying} design={setDesign} lesson={lesson} direct={!!jump} room={room} c={c} width={width} height={height} bottom={bottom} title={way.title(view.game, game.name)} onBack={onBack} stage={stage} status={status} transport={transport} tabs={tabs} tab={tab} setTab={setTab} />;
}

// A class: ideas and a quiz, with nothing to train.
function ClassLesson({ c, width, height, room, bottom, active, onBack, lesson, title, jump }) {
  const [tab, setTab, quizOver] = useLessonTab(lesson, jump), way = useWay();
  const tabs = [
    { key: 'ideas', label: 'Ideas', quiet: true, fill: true, render: () => (
      <Concepts lesson={lesson} jump={jump} c={c} active={active && tab === 'ideas'} onFinish={() => setTab('quiz')} finish="Take the quiz" />
    ) },
    { key: 'quiz', label: 'Quiz', quiet: true, alone: true, fill: true, render: () => <Practice lesson={lesson} c={c} active={active} onOver={quizOver} toIdeas={() => setTab('ideas')} toLab={() => setTab('lab')} /> },
    // hands-on labs, where the lesson has some. The youngest classes keep to the story and the quiz.
    ...(hasLab(lesson) && !way.easy ? [{ key: 'lab', label: 'Lab', quiet: true, alone: true, fill: true, render: () => <LabTab lesson={lesson} c={c} bottom={0} onBack={onBack} /> }] : []),
  ];
  return <LessonShell lesson={lesson} direct={!!jump} room={room} c={c} width={width} height={height} bottom={bottom} title={way.title(lesson, title)} onBack={onBack} tabs={tabs} tab={tab} setTab={setTab} />;
}

let opened = false; // the opening is for the start of the app, not for a change of profile

function Lessons() {
  const { dark, c } = useTheme();
  const window = useWindowDimensions(), insets = useSafeAreaInsets();
  const width = Math.min(window.width, 720), height = window.height - insets.top;
  const room = wideRoom(window.width - insets.left - insets.right, height);
  const [lesson, setLesson] = useState(null); // null = the home screen
  const [started, setStarted] = useState([]); // lessons opened so far stay alive, so a run is not lost
  const [screen, setScreen] = useState(null); // 'settings', 'progress' or 'mix', opened from the home screen
  const [learner, changeLearner] = useStored('learner');
  const [touring, setTouring] = useState(false); // the tour is showing: it came by itself, or was asked for again from Settings
  const [{ awake, screen: held }] = useStored('settings');
  useAwake(awake);
  useTurn(held);
  const [entered, setEntered] = useState(opened); // the opening has made way for the home screen
  const [profiles] = useStored('profiles'), alone = profiles.list.length < 2;
  const [jump, setJump] = useState(null); // an idea to go to: { lesson, idea }
  // Lessons are kept by class, as `maze@7`, because another class has other words.
  const way = useWay();
  const asking = screen === 'welcome' || screen === 'name', known = useRef(learner.level !== null && !!stageOf(learner) && learner.asked && (learner.voiced || !canSpeak) && (learner.turned || !canTurn));
  const [certificate, setCertificate] = useState(null);
  useEffect(() => { if (!known.current) setScreen('welcome'); }, []); // the first start
  // The tour comes once, when the learner is known and the home screen is free. It then stays until it is
  // ended, also while it opens a lesson to show the controls there.
  const tourDue = entered && due(learner, known.current && !asking && !lesson && !screen);
  useEffect(() => { if (tourDue) setTouring(true); }, [tourDue]);
  const open = (key, idea) => { setStarted((list) => (list.includes(way.key(key)) ? list : [...list, way.key(key)])); setJump(idea === undefined ? null : { lesson: way.key(key), idea }); setScreen(null); setLesson(key); };
  // A new learner who chose to start a lesson at the end of the welcome gets the tour before it. When the
  // tour is over, also when it is skipped, that lesson opens.
  const afterTour = useRef(null), toured = useRef(false);
  useEffect(() => {
    if (!touring && toured.current && afterTour.current) { open(afterTour.current); afterTour.current = null; }
    toured.current = touring;
  }, [touring]);
  // The Android back button returns to the list of lessons.
  useEffect(() => {
    if (Platform.OS !== 'android') return undefined;
    const press = BackHandler.addEventListener('hardwareBackPress', () => { if (!lesson && !screen) return false; setLesson(null); setScreen(null); return true; });
    return () => press.remove();
  }, [lesson, screen]);
  // A screen opens or closes. How deep each one lies tells which.
  const depth = lesson || ['settings', 'progress', 'mix', 'profiles'].includes(screen) ? 1 : screen ? 2 : 0, was = useRef({ depth, place: null }), at = `${lesson}-${screen}`;
  useEffect(() => {
    if (entered && was.current.place !== null && was.current.place !== at) sound(depth < was.current.depth ? 'back' : lesson ? 'dive' : 'open');
    was.current = { depth, place: at };
  }, [at, entered]);
  const shared = { c, width, height, ...room, room, bottom: insets.bottom, onBack: () => setLesson(null) };
  return (
    <OpenLesson.Provider value={open}>
    <View style={{ flex: 1, backgroundColor: c.page, paddingTop: insets.top, paddingLeft: insets.left, paddingRight: insets.right }}>
      <NavigationBar hidden={!!room && !!lesson} />
      <StatusBar hidden={!!room} style={dark || !entered || asking ? 'light' : 'dark'} />
      {asking && entered && <Page open quiet><Welcome key={screen} nameOnly={screen === 'name'} width={width} height={height} bottom={insets.bottom} again={known.current} onClose={known.current ? () => setScreen(null) : alone ? null : () => removeProfile(profiles.active)} onDone={(key) => { known.current = true; if (key && !due(learner, true)) { open(key); return; } afterTour.current = key; setScreen(null); }} /></Page>}
      {screen === 'settings' && <Page open><AppSettings openProfiles={() => setScreen('profiles')} openThemes={() => setScreen('themes')} openWelcome={() => setScreen('welcome')} openName={() => setScreen('name')} openTour={() => { setScreen(null); setTouring(true); }} c={c} width={width} bottom={insets.bottom} onBack={() => setScreen(null)} /></Page>}
      {screen === 'profiles' && <Page open><Profiles c={c} width={width} bottom={insets.bottom} onBack={() => setScreen(null)} openName={() => setScreen('name')} /></Page>}
      {screen === 'themes' && <Page open><Themes c={c} dark={dark} width={width} bottom={insets.bottom} onBack={() => setScreen('settings')} /></Page>}
      {screen === 'progress' && <Page open><Progress c={c} width={width} bottom={insets.bottom} onBack={() => setScreen(null)} open={open} openSettings={() => setScreen('settings')} openCertificate={(id) => { setCertificate(id); setScreen('certificate'); }} /></Page>}
      {screen === 'certificate' && <Page open><Certificate id={certificate} c={c} width={width} bottom={insets.bottom} onBack={() => setScreen('progress')} openName={() => setScreen('name')} /></Page>}
      {screen === 'mix' && <Page open><DailyMix c={c} width={width} bottom={insets.bottom} onBack={() => setScreen(null)} /></Page>}
      <Page open={!lesson && !asking && !screen} move="close" quiet><Home c={c} width={width} bottom={insets.bottom} open={open} started={started} entered={entered} openWelcome={() => setScreen('welcome')} openSettings={() => setScreen('settings')} openProgress={() => setScreen('progress')} openMix={() => setScreen('mix')} openProfiles={() => setScreen('profiles')} /></Page>
      {started.filter((id) => gradeOf(id) === way.grade).map((id) => {
        const key = baseOf(id), active = lesson === key, given = { ...shared, active, jump: jump && jump.lesson === id ? jump : null };
        return (
          <Page key={id} open={active} move="dive">
            {key === 'lab' ? <Lab {...given} width={width} />
              : key === 'school' ? <ClassLesson {...given} lesson="school" title="" />
              : PLAIN[key] ? <ClassLesson {...given} lesson={key} title={PLAIN[key]} />
                  : BY_KEY[key] ? <TrainLesson {...given} lesson={BY_KEY[key]} />
                    : key === 'digits' ? <DigitsLesson {...given} /> : <PuzzleLesson {...given} lesson={key} />}
          </Page>
        );
      })}
      <DriveSync />
      {!asking && <Celebrate c={c} top={insets.top} width={width} onPress={() => { setLesson(null); setScreen('progress'); }} />}
      {/* the tour comes once, when the learner is known and the home screen is free, and again when asked for */}
      {touring && <Tour c={c} width={width} top={insets.top} bottom={insets.bottom} openLesson={() => open(way.lessons[0].key)} closeLesson={() => setLesson(null)} onDone={() => { setTouring(false); changeLearner({ toured: true }); }} />}
      {!opened && <Opening c={c} width={window.width} height={window.height} onShown={hideSplash} onDone={() => setEntered(true)} onGone={() => { opened = true; }} />}
    </View>
    </OpenLesson.Provider>
  );
}

export default function App() {
  // What was saved is read first, so the app never flashes the wrong theme.
  const [ready, setReady] = useState(false);
  useEffect(() => { Promise.all([loadStore(), askCalm()]).finally(() => setReady(true)); }, []);
  const [{ active }] = useStored('profiles');
  return <SafeAreaProvider>{ready && <Lessons key={active} />}</SafeAreaProvider>;
}
