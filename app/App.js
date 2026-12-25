import { memo, useEffect, useMemo, useRef, useState } from 'react';
import {
  Animated, Easing, PanResponder, Platform, Pressable, ScrollView, StyleSheet, Text, View,
  useColorScheme, useWindowDimensions,
} from 'react-native';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import { hanoi, fewestMoves } from './core/hanoi';
import { MODELS } from './core/models';
import { BIGGER, DEFAULTS, LAST_SIZE, SPEEDS, useTrainer } from './useTrainer';

const PEGS = ['A', 'B', 'C'];
const DISCS = ['#f2c230', '#ef8a2b', '#e2513b', '#d13f7c', '#8f56c4', '#4a72d9', '#2ba6c9', '#58b368'];
const LIGHT = {
  page: '#ffffff', ink: '#12282c', soft: '#51666a', line: '#d5dfe0', panel: '#eef4f4',
  board: '#0e5a5e', wood: '#e9c79a', onBoard: '#ffffff', accent: '#0e5a5e', onAccent: '#ffffff',
  best: '#1f8a5b', long: '#c98a00', slips: '#d0662a', circles: '#c03a3a',
};
const DARK = {
  page: '#0b1a1c', ink: '#eaf3f3', soft: '#9db2b5', line: '#27393c', panel: '#14282b',
  board: '#0c4a4e', wood: '#d3ae7e', onBoard: '#ffffff', accent: '#7fd6cf', onAccent: '#06201f',
  best: '#4fc48d', long: '#e8b339', slips: '#ee8a50', circles: '#ee6f6f',
};
const OUTCOMES = {
  best: 'Solved in the fewest moves', long: 'Solved, but took extra moves',
  slips: 'Solved, with illegal tries on the way', circles: 'Failed: went in circles',
};
const SPEED_NAMES = ['Very slow', 'Slow', 'Steady', 'Quick', 'Fast', 'Very fast', 'Blur'];
const SETTINGS = [
  { key: 'rate', name: 'Learning rate', values: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
    help: 'How big a correction the network makes each time it studies. Too small is slow. Too big makes it jump around.' },
  { key: 'curiosity', name: 'Curiosity (exploration)', values: [0, 0.05, 0.1, 0.3, 0.6, 1],
    help: 'How often practice picks a random move, not the most promising one.', percent: true },
  { key: 'practiceMoves', name: 'Practice moves after a failure', values: [15, 30, 60, 120, 240, 480],
    help: 'How much trial and error it gets before trying again.' },
  { key: 'notes', name: 'Network memory', values: [4, 6, 8, 12, 16, 24],
    help: 'Note reader only. How many different notes it can hold while reading the discs. Too few and there is no room for the rule.' },
];
const show = (s, v) => (s.percent ? `${Math.round(v * 100)}%` : String(v));

// On the web the page may be told to be light or dark by its host.
function useTheme() {
  const system = useColorScheme();
  const [forced, setForced] = useState(null);
  useEffect(() => {
    if (Platform.OS !== 'web') return undefined;
    const root = document.documentElement;
    const read = () => setForced(root.dataset.theme || null);
    read();
    const watch = new MutationObserver(read);
    watch.observe(root, { attributes: true, attributeFilter: ['data-theme'] });
    return () => watch.disconnect();
  }, []);
  const dark = (forced || system) === 'dark';
  return { dark, c: dark ? DARK : LIGHT };
}

function Disc({ number, size, x, y, width, height, top, lift, delay, jump }) {
  const pos = useRef(new Animated.ValueXY({ x, y })).current;
  const was = useRef({ x, y, width });
  useEffect(() => {
    const from = was.current;
    was.current = { x, y, width };
    if (from.x === x && from.y === y) return;
    pos.stopAnimation();
    if (jump || delay < 60 || from.width !== width) { pos.setValue({ x, y }); return; }
    const go = (to, part) => Animated.timing(pos, {
      toValue: to, duration: delay * part, useNativeDriver: false, easing: Easing.inOut(Easing.quad),
    });
    Animated.sequence([
      go({ x: from.x, y: lift }, 0.24), go({ x, y: lift }, 0.3), go({ x, y }, 0.24),
    ]).start();
  }, [x, y, width, delay, jump, lift, pos]);
  return (
    <Animated.View style={[styles.disc, { width, height, borderRadius: height / 2, backgroundColor: DISCS[number - 1],
      left: pos.x, top: pos.y, borderColor: top ? '#ffffff' : 'rgba(0,0,0,0.18)' }]}>
      <Text style={[styles.discText, { fontSize: Math.min(15, height * 0.68), lineHeight: height - 3 }]}>{number}</Text>
    </Animated.View>
  );
}

function Board({ view, c, width }) {
  const { position, size, delay, last } = view;
  const height = Math.round(Math.min(330, Math.max(230, width * 0.62)));
  const base = height - 40, column = width / 3;
  const thick = Math.min(30, (base - 74) / size);
  const fresh = view.jump;
  const count = [0, 0, 0];
  const discs = position.map((peg, i) => {
    const number = size - i, w = column * (0.3 + 0.56 * (size === 1 ? 0.6 : (number - 1) / (size - 1)));
    const level = count[peg]++;
    return { number, w, peg, x: column * (peg + 0.5) - w / 2, y: base - thick * (level + 1) };
  });
  const refused = last && !last.next && !view.outcome ? hanoi.moves[last.move] : null;
  return (
    <View style={{ height, width, backgroundColor: c.board }} accessible accessibilityRole="image" accessibilityLabel={`Discs, largest first, on pegs ${position.map((p) => PEGS[p]).join(' ')}`}>
      {PEGS.map((name, p) => (
        <View key={name} pointerEvents="none" style={StyleSheet.absoluteFill}>
          <View style={{ position: 'absolute', left: column * (p + 0.5) - 5, width: 10, top: base - thick * size - 22,
            bottom: 40, backgroundColor: c.wood, borderTopLeftRadius: 5, borderTopRightRadius: 5 }} />
          <Text style={[styles.peg, { left: column * p, width: column, top: base + 13, color: c.onBoard }]}>
            {name}{p === 2 ? ' (goal)' : ''}
          </Text>
        </View>
      ))}
      <View style={{ position: 'absolute', left: 5, right: 5, top: base, height: 10, borderRadius: 5, backgroundColor: c.wood }} />
      {discs.map((d) => (
        <Disc key={`${size}-${d.number}`} number={d.number} size={size} x={d.x} y={d.y} width={d.w} height={thick - 2}
          top={last && last.next && last.position[size - d.number] !== last.next[size - d.number]}
          lift={Math.max(4, base - thick * size - 22 - thick)} delay={delay} jump={fresh} />
      ))}
      {refused && (
        <View style={[styles.refused, { left: column * (refused[1] + 0.5) - 48 }]}>
          <Text style={styles.refusedText}>Not allowed</Text>
        </View>
      )}
    </View>
  );
}

function Slider({ value, count, onChange, c, label, text }) {
  const width = useRef(1), latest = useRef(onChange);
  latest.current = onChange;
  const responder = useMemo(() => {
    const set = (e) => latest.current(Math.max(0, Math.min(count - 1, Math.round((e.nativeEvent.locationX - 14) / (width.current - 28) * (count - 1)))));
    return PanResponder.create({
      onStartShouldSetPanResponder: () => true, onMoveShouldSetPanResponder: () => true,
      onPanResponderTerminationRequest: () => false, onPanResponderGrant: set, onPanResponderMove: set,
    });
  }, [count]);
  const step = (by) => onChange(Math.max(0, Math.min(count - 1, value + by)));
  const web = Platform.OS === 'web' ? {
    tabIndex: 0,
    onKeyDown: (e) => { const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (by) { e.preventDefault(); step(by); } },
  } : {};
  return (
    <View {...responder.panHandlers} {...web} accessible role="slider" aria-label={label}
      aria-valuemin={0} aria-valuemax={count - 1} aria-valuenow={value} aria-valuetext={text}
      accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
      onAccessibilityAction={(e) => step(e.nativeEvent.actionName === 'increment' ? 1 : -1)}
      onLayout={(e) => { width.current = e.nativeEvent.layout.width; }} style={styles.slider}>
      <View pointerEvents="none" style={{ marginHorizontal: 14 }}>
        <View style={{ height: 6, borderRadius: 3, backgroundColor: c.line }} />
        <View style={{ position: 'absolute', height: 6, borderRadius: 3, backgroundColor: c.accent, width: `${value / (count - 1) * 100}%` }} />
        <View style={{ position: 'absolute', left: `${value / (count - 1) * 100}%`, marginLeft: -13, top: -10, width: 26, height: 26,
          borderRadius: 13, backgroundColor: c.accent, borderWidth: 3, borderColor: c.page }} />
      </View>
    </View>
  );
}

function Button({ title, onPress, c, main, disabled, grow }) {
  return (
    <Pressable onPress={onPress} disabled={disabled} accessibilityRole="button"
      style={({ pressed }) => [styles.button, grow && { flex: 1 }, { backgroundColor: main ? c.accent : c.panel, opacity: disabled ? 0.45 : pressed ? 0.75 : 1 }]}>
      <Text style={{ color: main ? c.onAccent : c.ink, fontSize: 16, fontWeight: '700' }}>{title}</Text>
    </Pressable>
  );
}

const Heading = ({ children, c }) => <Text accessibilityRole="header" style={[styles.heading, { color: c.ink }]}>{children}</Text>;

const moveName = (m) => hanoi.moves[m].map((p) => PEGS[p]).join(' to ');
const STAGES = { attempt: 'Try', practice: 'Practise', study: 'Study' };

function whatHappened(view) {
  const { last, outcome, size, kind, round, step } = view;
  if (view.ended && view.gaveUp) return `Stopped after ${view.gaveUp.attempts} attempts without getting past ${view.gaveUp.reached} ${view.gaveUp.reached === 1 ? 'disc' : 'discs'}. Try other settings below.`;
  if (view.ended) return 'Finished. It solved every size from 1 to 8 discs.';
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
    return view.test ? 'Starting from a mixed-up position it was never shown.' : `Trying ${size} ${size === 1 ? 'disc' : 'discs'} from the start, with no help.`;
  }
  const [from, to] = hanoi.moves[last.move], cost = kind === 'practice' ? ' Cost 1.' : '';
  if (last.next) return `Moved disc ${size - last.position.lastIndexOf(from)} from ${PEGS[from]} to ${PEGS[to]}.${cost}${last.finished ? ' Solved, so nothing more to pay.' : ''}`;
  if (!last.position.includes(from)) return `Tried ${PEGS[from]} to ${PEGS[to]}, but ${PEGS[from]} is empty.${cost}`;
  return `Tried ${PEGS[from]} to ${PEGS[to]}, but a bigger disc can't go on a smaller one.${cost}`;
}

const CHANGED = '#ef8a2b';

// The network drawn as it reads one position: a column of notes per disc, then the moves.
// Teal brightness is how strongly it leans to each note. The ring is the note it settles on.
// With `blame`, orange shows how much each note is held responsible for a wrong move.
function Diagram({ e, size, K, c, width, blame, wanted }) {
  const inner = width - 32, movesW = 66, colW = (inner - movesW) / size;
  const dot = Math.max(5, Math.min(12, Math.floor(200 / K))), top = 40, rowH = (K * dot) / 6;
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
    <View style={{ height: top + K * dot + 8, marginTop: 10 }}>
      {Array.from({ length: size }, (_, i) => (
        <View key={i} style={{ position: 'absolute', left: colW * i, width: colW, alignItems: 'center' }}>
          <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700' }}>{size - i}</Text>
          <Text style={{ color: c.soft, fontSize: 13 }}>{e ? PEGS[e.position[i]] : ' '}</Text>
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
        {hanoi.moves.map((_, m) => {
          const chosen = e && e.move === m, bad = chosen && (!e.next || (wanted !== undefined && wanted !== m));
          return (
            <View key={m} style={{ height: rowH, justifyContent: 'center', paddingLeft: 8 }}>
              <View style={{ position: 'absolute', left: 8, top: 2, bottom: 2, borderRadius: 4, backgroundColor: bad ? c.circles : c.accent,
                width: e ? `${Math.max(4, e.glow.moves[m] * 100)}%` : 0, opacity: chosen ? 1 : 0.35 }} />
              {wanted === m && <View style={{ position: 'absolute', left: 6, right: 0, top: 0, bottom: 0, borderRadius: 5, borderWidth: 2, borderColor: c.best }} />}
              <Text style={{ color: chosen ? c.onAccent : c.ink, fontSize: 13, fontWeight: chosen ? '800' : '400', paddingLeft: 5 }}>{moveName(m)}</Text>
            </View>
          );
        })}
      </View>
      <View pointerEvents="none" style={StyleSheet.absoluteFill}>{lines}</View>
    </View>
  );
}

function Inside({ view, c, width }) {
  const e = view.last && view.last.glow ? view.last : null;
  return (
    <View style={styles.block}>
      <Heading c={c}>Inside the network</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        It reads the discs from biggest to smallest. Each column is its memory after one disc: {view.notes} possible notes, and the
        brighter a note glows the more it leans that way. The ringed note is the one it settles on. The last note picks the move.
      </Text>
      <Diagram e={e} size={view.size} K={view.notes} c={c} width={width} />
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>
        Top row: disc number and the peg it is on. {e ? '' : 'Waiting for the next move.'}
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
const AnswerGrid = memo(({ now, was, K, c, width }) => (
  <View style={{ width, height: 6 * 14, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
    {hanoi.moves.map((_, m) => (
      <View key={m} style={{ flex: 1, flexDirection: 'row' }}>
        {Array.from({ length: K }, (_, n) => <View key={n} style={cellStyle(now[n * 6 + m], was ? Math.abs(now[n * 6 + m] - was[n * 6 + m]) : 0, c)} />)}
      </View>
    ))}
  </View>
));

// Everything the network has learned so far: its weights, shown as probabilities.
// With `was`, the cells that changed are orange. With `e`, boxes mark the cells in use.
function Weights({ now, was, e, K, c, width, children, title }) {
  const inner = width - 32, w = Math.floor((inner - 16) / 3), cell = w / K, answerCell = inner / K;
  return (
    <View style={styles.block}>
      <Heading c={c}>{title}</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{children}</Text>
      <View style={{ flexDirection: 'row', gap: 8, marginTop: 10 }}>
        {PEGS.map((name, s) => (
          <View key={name}>
            <Text style={{ color: c.ink, fontSize: 13, lineHeight: 16, fontWeight: '700', marginBottom: 3 }}>Disc on {name}</Text>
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
        <AnswerGrid now={now.answer} was={was && was.answer} K={K} c={c} width={inner} />
        {e && <View pointerEvents="none" style={{ position: 'absolute', left: e.notes[e.notes.length - 1] * answerCell - 2, top: e.move * 14 - 2,
          width: answerCell + 4, height: 18, borderWidth: 2, borderColor: c.ink, borderRadius: 3 }} />}
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Rows from the top: {hanoi.moves.map((_, m) => moveName(m)).join(', ')}.</Text>
    </View>
  );
}

// Practice: the reward for the move just tried, and what the notebook now says about
// the position it was tried from.
function Notebook({ view, c }) {
  const e = view.last;
  const worst = e ? Math.max(1, ...Array.from(e.ratings, (v, m) => (e.tried[m] ? -v : 0))) : 1;
  const top = e ? Math.max(...Array.from(e.ratings).filter((_, m) => e.tried[m])) : 0;
  return (
    <View style={styles.block}>
      <Heading c={c}>Learning from reward</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        Nobody tells it which move is good. The only signal is the cost: 1 for every move, legal or not, until the puzzle is solved.
        In a notebook it keeps, for each position, its guess of how many moves each choice will take to finish. After every try it
        rewrites one line: 1 for this move, plus the best line of wherever it landed. Good news travels backwards from the solved
        position one line at a time. This is Q-learning.
      </Text>
      {e && (
        <View style={{ marginTop: 12 }}>
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>
            Its notebook page for the position it just moved from
          </Text>
          {hanoi.moves.map((_, m) => {
            const tried = e.tried[m], n = Math.round(-e.ratings[m]), just = e.move === m;
            return (
              <View key={m} style={{ flexDirection: 'row', alignItems: 'center', minHeight: 30, marginTop: 4, borderRadius: 6,
                backgroundColor: just ? c.panel : 'transparent', paddingHorizontal: 6 }}>
                <Text style={{ color: c.ink, fontSize: 14, width: 54, fontWeight: just ? '800' : '400' }}>{moveName(m)}</Text>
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
  const e = x && x.glow ? { ...x, next: true } : null;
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
            {e && <Diagram e={e} size={x.position.length} K={K} c={c} width={width} wanted={x.wanted} blame={step >= 2 ? x.blame : null} />}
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
            Backpropagation: the error at the move is traced backwards, disc by disc. Orange shows which notes are most to
            blame. The connections that led to those notes are weakened, and the ones leading towards the right move are strengthened.
          </Text>
        )}
      </View>
      {step >= 3 && round.after && (
        <Weights now={round.after} was={round.before} K={K} c={c} width={width} title="What changed">
          Orange marks the connections that changed noticeably in this study session (40 small corrections over many positions).
          {round.shaken ? ' It had been stuck for a while, so its weights were first shaken loose, and it is relearning from the notebook.' : ''}
          The network now picks the best move in {study.rightAfter} of {study.known} positions.
          {x ? ` On the one above it now picks ${moveName(x.moveAfter)}, which is ${x.fixed ? 'right' : 'still wrong, so it will take more rounds'}.` : ''}
        </Weights>
      )}
    </>
  );
}

const History = memo(({ history, c, replay }) => {
  const sizes = Array.from({ length: LAST_SIZE }, (_, i) => i + 1).filter((s) => history.some((h) => h.size === s));
  return (
    <View style={styles.block}>
      <Heading c={c}>Every attempt so far</Heading>
      <Text style={[styles.body, { color: c.soft }]}>Tap an attempt to watch it again.</Text>
      {sizes.map((s) => (
        <View key={s} style={[styles.row, { borderColor: c.line }]}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', width: 66, paddingTop: 10 }}>{s} {s === 1 ? 'disc' : 'discs'}</Text>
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
}, (a, b) => a.history === b.history && a.c === b.c);

const percent = (share) => `${Math.floor(share * 1000) / 10}%`;

function Finished({ done, c, model }) {
  const untouched = Array.from({ length: LAST_SIZE }, (_, i) => i + 1).filter((s) => !done.practisedSizes.includes(s));
  const far = done.fifty !== null;
  return (
    <View style={[styles.finished, { backgroundColor: c.panel }]}>
      <Text style={{ color: c.ink, fontSize: 34, fontWeight: '800' }}>{percent(far ? done.fifty : done.bigger)}</Text>
      <Text style={[styles.body, { color: c.ink }]}>
        best moves chosen in 500 random positions with {far ? 50 : BIGGER} discs, a size it never saw.
        {far ? '' : ` ${BIGGER} discs is the most this model is marked on.`}
      </Text>
      <Text style={[styles.body, { color: c.soft }]}>
        The {MODELS[model].name.toLowerCase()} took {done.attempts} attempts and {done.practised.toLocaleString()} practice moves.
        {untouched.length > 0 && ` It never practised ${untouched.join(', ')} discs.${model === 'reader' ? ' The rule it found on smaller puzzles simply worked.' : ''}`}
      </Text>
    </View>
  );
}

// A fresh mixed-up position at any moment, to see how far the model's knowledge reaches.
function TestIt({ c, tryScrambled }) {
  return (
    <View style={styles.block}>
      <Heading c={c}>Is it a rule or a memory? Test it</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        Each tap mixes the discs up in a new way and lets it play, at any point in training.
        Try a size bigger than it has reached, to see whether what it knows carries over.
      </Text>
      <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
        {[3, 4, 5, 6, 7, 8].map((n) => <Button key={n} c={c} main title={`${n} discs`} onPress={() => tryScrambled(n)} />)}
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

function Settings({ t, c }) {
  const [draft, setDraft] = useState(DEFAULTS);
  return (
    <View style={styles.block}>
      <Heading c={c}>Choose the model</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        All three are taught in exactly the same way. Train each one, test it on mixed-up positions, and compare the runs below.
      </Text>
      <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 10, marginBottom: 26 }}>
        {Object.entries(MODELS).map(([key, m]) => {
          const on = draft.model === key;
          return (
            <Pressable key={key} onPress={() => setDraft((d) => ({ ...d, model: key }))} role="radio" aria-checked={on}
              style={{ borderRadius: 12, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: on ? c.panel : 'transparent', padding: 12 }}>
              <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{m.name}{on ? '  ✓' : ''}</Text>
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 2 }}>{m.about}</Text>
            </Pressable>
          );
        })}
      </View>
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
        </View>
      ))}
      <View style={[styles.buttons, { marginTop: 20 }]}>
        <Button c={c} main grow title="Train again" onPress={() => t.start(draft, t.seed)} />
        <Button c={c} grow title="New random start" onPress={() => t.start(draft, Math.floor(Math.random() * 1e6))} />
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>
        Train again keeps the same random start, so any difference comes from your change. Luck matters too, so try a few random starts before you trust a result.
      </Text>
      {t.runs.length > 0 && (
        <View style={{ marginTop: 22 }}>
          <Heading c={c}>Your runs</Heading>
          {t.runs.map((r, i) => {
            const changed = SETTINGS.filter((s) => r.settings[s.key] !== DEFAULTS[s.key]).map((s) => `${s.name.toLowerCase()} ${show(s, r.settings[s.key])}`);
            const most = Math.max(...t.runs.map((x) => x.attempts));
            return (
              <View key={i} style={{ marginTop: 12 }}>
                <Text style={{ color: c.ink, fontSize: 15 }}>Run {i + 1}, start {r.seed}: {MODELS[r.settings.model].name}, {changed.join(', ') || 'standard settings'}</Text>
                <View style={{ height: 12, borderRadius: 6, marginVertical: 5, backgroundColor: r.reached ? c.circles : c.best, width: `${r.attempts / most * 100}%` }} />
                <Text style={{ color: c.soft, fontSize: 14 }}>{r.reached ? `Stopped after ${r.attempts} attempts, still on ${r.reached} ${r.reached === 1 ? 'disc' : 'discs'}` : `Finished 1 to 8 discs in ${r.attempts} attempts`}. Best move on {BIGGER} discs: {percent(r.bigger)}</Text>
              </View>
            );
          })}
        </View>
      )}
    </View>
  );
}

function Screen() {
  const { dark, c } = useTheme();
  const t = useTrainer();
  const window = useWindowDimensions(), insets = useSafeAreaInsets();
  const width = Math.min(window.width, 720);
  const { view } = t;
  const scroller = useRef(null);
  if (!view) return <View style={{ flex: 1, backgroundColor: c.page }} />;
  const toTop = () => scroller.current && scroller.current.scrollTo({ y: 0, animated: true });
  const actions = { ...t, start: (...a) => { t.start(...a); toTop(); }, replay: (h) => { t.replay(h); toTop(); },
    tryScrambled: (n) => { t.tryScrambled(n); toTop(); } };
  const ended = view.ended;
  const stages = view.test || view.round.mastered ? ['attempt'] : ['attempt', 'practice', 'study'];
  return (
    <View style={{ flex: 1, backgroundColor: c.page, paddingTop: insets.top }}>
      <StatusBar style={dark ? 'light' : 'dark'} />
      <ScrollView ref={scroller} contentContainerStyle={{ width, alignSelf: 'center', paddingBottom: insets.bottom + 40 }}>
        <View style={styles.header}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 28, lineHeight: 32, fontWeight: '800' }}>Watch it learn Hanoi</Text>
          <View style={styles.ladder}>
            {Array.from({ length: LAST_SIZE }, (_, i) => i + 1).map((s) => {
              const passed = t.history.some((h) => h.size === s && h.mastered), now = s === view.size;
              return (
                <View key={s} accessible accessibilityLabel={`${s} discs ${passed ? 'learned' : now ? 'in progress' : 'not started'}`}
                  style={[styles.rung, { backgroundColor: passed ? c.best : c.panel, borderColor: now ? c.ink : 'transparent' }]}>
                  <Text style={{ color: passed ? c.page : c.ink, fontSize: 15, fontWeight: '700' }}>{s}</Text>
                </View>
              );
            })}
          </View>
        </View>

        <Board view={view} c={c} width={width} />

        <View style={styles.block}>
          <View style={styles.between}>
            <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>
              {view.test ? `Test from a mixed-up start, ${view.size} discs` : `Attempt ${view.attempt}`}
            </Text>
            <Text style={{ color: c.soft, fontSize: 15 }}>
              {view.kind === 'attempt' ? `${view.moves} ${view.moves === 1 ? 'move' : 'moves'} (fewest possible ${view.fewest})`
                : view.kind === 'practice' ? `Practice move ${view.step} of ${view.steps}` : `Step ${view.step} of ${view.steps}`}
            </Text>
          </View>
          <View style={styles.stages}>
            {stages.map((k, i) => (
              <View key={k} style={[styles.stage, { backgroundColor: k === view.kind ? c.accent : c.panel }]}>
                <Text style={{ color: k === view.kind ? c.onAccent : c.soft, fontSize: 14, fontWeight: '700' }}>{i + 1}. {STAGES[k]}</Text>
              </View>
            ))}
          </View>
          <Text accessibilityLiveRegion="polite" style={{ color: view.outcome ? c[view.outcome] : c.ink, fontSize: 16, lineHeight: 22, minHeight: 44, marginTop: 4, fontWeight: view.outcome ? '700' : '400' }}>
            {whatHappened(view)}
          </Text>
          <View style={styles.buttons}>
            <Button c={c} grow title="Back" disabled={view.atStart} onPress={t.back} />
            <Button c={c} main grow title={t.playing ? 'Pause' : 'Play'} disabled={ended} onPress={() => t.setPlaying(!t.playing)} />
            <Button c={c} grow title="Step" disabled={ended} onPress={t.step} />
            <Button c={c} grow title="Skip" disabled={ended} onPress={t.skip} />
          </View>
          <View style={[styles.between, { marginTop: 16 }]}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Speed</Text>
            <Text style={{ color: c.ink, fontSize: 16 }}>{SPEED_NAMES[t.speed]}</Text>
          </View>
          <Slider c={c} label="Speed" text={SPEED_NAMES[t.speed]} count={SPEEDS.length} value={t.speed} onChange={t.setSpeed} />
          <Pressable onPress={() => t.setShowPractice(!t.showPractice)} role="checkbox" aria-checked={t.showPractice} style={styles.check}>
            <View style={[styles.tick, { borderColor: c.accent, backgroundColor: t.showPractice ? c.accent : 'transparent' }]}>
              <Text style={{ color: c.onAccent, fontWeight: '800', fontSize: 15, lineHeight: 20 }}>{t.showPractice ? '✓' : ''}</Text>
            </View>
            <Text style={{ color: c.ink, fontSize: 16, flex: 1 }}>Show the practice moves (turn off to go faster)</Text>
          </Pressable>
        </View>

        {view.done && <Finished done={view.done} c={c} model={view.model} />}
        {view.kind === 'attempt' && (view.model === 'reader' ? <Inside view={view} c={c} width={width} /> : <AboutModel model={view.model} c={c} />)}
        {view.kind === 'attempt' && view.round.before && (
          <Weights now={view.round.before} e={view.last && view.last.glow ? view.last : null} K={view.notes} c={c} width={width} title="What it knows so far">
            These are its weights. One table per peg: if the disc it is reading is on that peg, each row (the note it holds) points
            to a column (the note it switches to). Boxes mark the connections used for the current move.
          </Weights>
        )}
        {view.kind === 'practice' && <Notebook view={view} c={c} />}
        {view.kind === 'study' && <Study view={view} c={c} width={width} />}
        <TestIt c={c} tryScrambled={actions.tryScrambled} />
        <History history={t.history} c={c} replay={actions.replay} />
        <Settings t={actions} c={c} />
      </ScrollView>
    </View>
  );
}

export default function App() {
  return <SafeAreaProvider><Screen /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  header: { paddingHorizontal: 16, paddingTop: 16, paddingBottom: 14 },
  ladder: { flexDirection: 'row', gap: 6, marginTop: 12 },
  rung: { flex: 1, height: 34, borderRadius: 8, borderWidth: 2, alignItems: 'center', justifyContent: 'center' },
  disc: { position: 'absolute', borderWidth: 1.5, alignItems: 'center', justifyContent: 'center' },
  discText: { color: '#1b1b1b', fontWeight: '800' },
  peg: { position: 'absolute', textAlign: 'center', fontSize: 14, fontWeight: '700' },
  refused: { position: 'absolute', top: 8, width: 96, borderRadius: 8, backgroundColor: '#c03a3a', paddingVertical: 4 },
  refusedText: { color: '#ffffff', textAlign: 'center', fontSize: 14, fontWeight: '700' },
  block: { paddingHorizontal: 16, paddingTop: 18 },
  body: { fontSize: 16, lineHeight: 23, marginTop: 4 },
  heading: { fontSize: 20, lineHeight: 26, fontWeight: '800' },
  between: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 6 },
  buttons: { flexDirection: 'row', gap: 8, marginTop: 10 },
  button: { minHeight: 48, borderRadius: 12, paddingHorizontal: 10, alignItems: 'center', justifyContent: 'center' },
  slider: { height: 44, justifyContent: 'center', touchAction: 'pan-y', cursor: 'pointer' },
  check: { flexDirection: 'row', alignItems: 'center', minHeight: 44, gap: 10 },
  tick: { width: 24, height: 24, borderRadius: 6, borderWidth: 2, alignItems: 'center', justifyContent: 'center' },
  notes: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 12 },
  note: { borderRadius: 10, paddingHorizontal: 12, paddingVertical: 8, minWidth: 84 },
  row: { flexDirection: 'row', borderTopWidth: 1, paddingVertical: 8, marginTop: 8 },
  attempts: { flex: 1, flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  attempt: { minWidth: 40, height: 40, borderRadius: 8, paddingHorizontal: 6, alignItems: 'center', justifyContent: 'center' },
  key: { gap: 6, marginTop: 12 },
  keyItem: { flexDirection: 'row', alignItems: 'center' },
  stages: { flexDirection: 'row', gap: 6, marginTop: 8 },
  stage: { borderRadius: 14, paddingHorizontal: 12, paddingVertical: 5 },
  finished: { marginHorizontal: 16, marginTop: 18, padding: 16, borderRadius: 14 },
});
