import { memo, useEffect, useMemo, useRef, useState } from 'react';
import {
  Animated, Easing, PanResponder, Platform, Pressable, ScrollView, StyleSheet, Text, View,
  useColorScheme, useWindowDimensions,
} from 'react-native';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import { hanoi, fewestMoves } from './core/hanoi';
import { DEFAULTS, LAST_SIZE, SPEEDS, useTrainer } from './useTrainer';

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
    help: 'How many different notes it can hold while reading the discs. Too few and there is no room for the rule.' },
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
  const jump = useRef({});
  // A new game puts the discs straight into place, with no flying.
  const game = `${view.runId}-${view.kind}-${view.attempt}-${view.replaying}-${size}`;
  const fresh = jump.current.game !== game || (view.kind === 'practice' && last && last.next !== position);
  useEffect(() => { jump.current.game = game; });
  const count = [0, 0, 0];
  const discs = position.map((peg, i) => {
    const number = size - i, w = column * (0.3 + 0.56 * (size === 1 ? 0.6 : (number - 1) / (size - 1)));
    const level = count[peg]++;
    return { number, w, peg, x: column * (peg + 0.5) - w / 2, y: base - thick * (level + 1) };
  });
  const refused = last && !last.next && !view.outcome ? hanoi.moves[last.move] : null;
  return (
    <View style={{ height, width, backgroundColor: c.board }} accessibilityLabel={`Discs, largest first, on pegs ${position.map((p) => PEGS[p]).join(' ')}`}>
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

function whatHappened(view) {
  const { last, outcome, size, kind, done, replaying, mastered, shaken } = view;
  if (done && !replaying) return 'Finished. It solved every size from 1 to 8 discs.';
  if (outcome) {
    if (replaying || mastered) return `${OUTCOMES[outcome]}.`;
    if (shaken) return `${OUTCOMES[outcome]}. Stuck for a while, so it loosens its habits and tries afresh.`;
    if (outcome === 'best') return 'Solved in the fewest moves, but still unsure from other positions, so it practises more.';
    return `${OUTCOMES[outcome]}. Practising before the next try.`;
  }
  if (!last) return kind === 'practice' ? 'Practising from mixed-up positions.' : (view.test ? 'Starting from a mixed-up position it was never shown.' : `Trying ${size} ${size === 1 ? 'disc' : 'discs'} from the start.`);
  const [from, to] = hanoi.moves[last.move];
  if (last.next) return `Moved disc ${size - last.position.lastIndexOf(from)} from ${PEGS[from]} to ${PEGS[to]}.`;
  if (!last.position.includes(from)) return `Tried ${PEGS[from]} to ${PEGS[to]}, but ${PEGS[from]} is empty.`;
  return `Tried ${PEGS[from]} to ${PEGS[to]}, but a bigger disc can't go on a smaller one.`;
}

// The network drawn as it reads one position: a column of notes per disc, then the moves.
// Brightness is how strongly it leans to each note. The ring is the note it settles on.
function Inside({ view, c, width }) {
  const { last, size, notes: K } = view;
  const e = last && last.glow ? last : null;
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
    <View style={styles.block}>
      <Heading c={c}>Inside the network</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        It reads the discs from biggest to smallest. Each column is its memory after one disc: {K} possible notes, and the
        brighter a note glows the more it leans that way. The ringed note is the one it settles on. The last note picks the move.
      </Text>
      <View style={{ height: top + K * dot + 8, marginTop: 10 }}>
        {Array.from({ length: size }, (_, i) => (
          <View key={i} style={{ position: 'absolute', left: colW * i, width: colW, alignItems: 'center' }}>
            <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700' }}>{size - i}</Text>
            <Text style={{ color: c.soft, fontSize: 13 }}>{e ? PEGS[e.position[i]] : ''}</Text>
            <View style={{ marginTop: top - 36 }}>
              {Array.from({ length: K }, (_, n) => (
                <View key={n} style={{ width: Math.min(colW - 6, 26), height: dot - 1, marginBottom: 1, borderRadius: 3, backgroundColor: c.panel }}>
                  <View style={{ flex: 1, borderRadius: 3, backgroundColor: c.accent, opacity: e ? Math.sqrt(e.glow.notes[i][n]) : 0,
                    borderWidth: e && e.notes[i + 1] === n ? 1.5 : 0, borderColor: c.ink }} />
                </View>
              ))}
            </View>
          </View>
        ))}
        <View style={{ position: 'absolute', left: inner - movesW, width: movesW, top: 0 }}>
          <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', height: top - 4, textAlign: 'right' }}>Move</Text>
          {hanoi.moves.map(([from, to], m) => {
            const chosen = e && e.move === m;
            return (
              <View key={m} style={{ height: rowH, justifyContent: 'center', paddingLeft: 8 }}>
                <View style={{ position: 'absolute', left: 8, top: 2, bottom: 2, borderRadius: 4, backgroundColor: chosen && !e.next ? c.circles : c.accent,
                  width: e ? `${Math.max(4, e.glow.moves[m] * 100)}%` : 0, opacity: chosen ? 1 : 0.35 }} />
                <Text style={{ color: chosen ? c.onAccent : c.ink, fontSize: 13, fontWeight: chosen ? '800' : '400', paddingLeft: 5 }}>{PEGS[from]} to {PEGS[to]}</Text>
              </View>
            );
          })}
        </View>
        <View pointerEvents="none" style={StyleSheet.absoluteFill}>{lines}</View>
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>
        Top row: disc number and the peg it is on. {e ? '' : 'Waiting for the next move.'}
        {e && !e.next ? 'Its favourite move was refused, so it will try the next brightest.' : ''}
      </Text>
    </View>
  );
}

const CHANGED = '#ef8a2b';
// One table of weights as a grid of cells. Brighter = stronger. Orange = just corrected.
const Grid = memo(({ now, was, offset, rows, cols, c, width, height }) => (
  <View style={{ width, height, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
    {Array.from({ length: rows }, (_, i) => (
      <View key={i} style={{ flex: 1, flexDirection: 'row' }}>
        {Array.from({ length: cols }, (_, j) => {
          const p = now[offset + i * cols + j], d = was ? Math.abs(p - was[offset + i * cols + j]) : 0;
          return <View key={j} style={{ flex: 1, backgroundColor: d > 0.03 ? CHANGED : c.accent, opacity: d > 0.03 ? Math.min(1, 0.4 + d * 1.5) : p }} />;
        })}
      </View>
    ))}
  </View>
));

// Everything the network has learned so far: its weights, shown as probabilities.
function Weights({ view, c, width }) {
  const { result, notes: K, last, outcome, kind } = view;
  if (!result || !result.before) return null;
  const corrected = !!result.after && (!!outcome || kind === 'practice');
  const now = corrected ? result.after : result.before, was = corrected ? result.before : null;
  const inner = width - 32, w = Math.floor((inner - 16) / 3), cell = w / K;
  const e = last && last.glow && !corrected ? last : null;
  const answerCell = inner / K;
  let amount = 0;
  if (was) for (let i = 0; i < now.change.length; i++) amount += Math.abs(now.change[i] - was.change[i]) > 0.03;
  return (
    <View style={styles.block}>
      <Heading c={c}>{corrected ? 'What it just corrected' : 'What it knows so far'}</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        {corrected
          ? `After practising, it compared its choices with what practice showed and nudged every connection that pointed the wrong way. This is backpropagation. Orange marks the ${amount} connections that changed noticeably.`
          : 'These are its weights. One table per peg: if the disc it is reading is on that peg, each row (the note it holds) points to a column (the note it switches to). Boxes mark the connections used for the current move.'}
      </Text>
      <View style={{ flexDirection: 'row', gap: 8, marginTop: 10 }}>
        {PEGS.map((name, s) => (
          <View key={name}>
            <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', marginBottom: 3 }}>Disc on {name}</Text>
            <Grid now={now.change} was={was && was.change} offset={s * K * K} rows={K} cols={K} c={c} width={w} height={w} />
            {e && e.position.map((peg, i) => peg === s && (
              <View key={i} pointerEvents="none" style={{ position: 'absolute', left: e.notes[i + 1] * cell - 2, top: 19 + e.notes[i] * cell - 2,
                width: cell + 4, height: cell + 4, borderWidth: 2, borderColor: c.ink, borderRadius: 3 }} />
            ))}
          </View>
        ))}
      </View>
      <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', marginTop: 12, marginBottom: 3 }}>Which move each final note picks (one column per note)</Text>
      <View style={{ flexDirection: 'row' }}>
        <View>
          <AnswerGrid now={now.answer} was={was && was.answer} K={K} c={c} width={inner} />
          {e && <View pointerEvents="none" style={{ position: 'absolute', left: e.notes[e.notes.length - 1] * answerCell - 2, top: e.move * 14 - 2,
            width: answerCell + 4, height: 18, borderWidth: 2, borderColor: c.ink, borderRadius: 3 }} />}
        </View>
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Rows from the top: {hanoi.moves.map(([a, b]) => `${PEGS[a]} to ${PEGS[b]}`).join(', ')}.</Text>
    </View>
  );
}

// The answer table is stored note by note. Drawn here with moves as rows.
const AnswerGrid = memo(({ now, was, K, c, width }) => (
  <View style={{ width, height: 6 * 14, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
    {hanoi.moves.map((_, m) => (
      <View key={m} style={{ flex: 1, flexDirection: 'row' }}>
        {Array.from({ length: K }, (_, n) => {
          const p = now[n * 6 + m], d = was ? Math.abs(p - was[n * 6 + m]) : 0;
          return <View key={n} style={{ flex: 1, backgroundColor: d > 0.03 ? CHANGED : c.accent, opacity: d > 0.03 ? Math.min(1, 0.4 + d * 1.5) : p }} />;
        })}
      </View>
    ))}
  </View>
));

function History({ history, c, replay }) {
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
}

function Finished({ done, c, tryScrambled }) {
  const untouched = Array.from({ length: LAST_SIZE }, (_, i) => i + 1).filter((s) => !done.practisedSizes.includes(s));
  return (
    <View style={[styles.finished, { backgroundColor: c.panel }]}>
      <Text style={{ color: c.ink, fontSize: 34, fontWeight: '800' }}>{Math.floor(done.fifty * 1000) / 10}%</Text>
      <Text style={[styles.body, { color: c.ink }]}>
        best moves chosen in 500 random positions with 50 discs, a size it never saw.
      </Text>
      <Text style={[styles.body, { color: c.soft }]}>
        It took {done.attempts} attempts and {done.practised.toLocaleString()} practice moves.
        {untouched.length > 0 && ` It never practised ${untouched.join(', ')} discs. The rule it found on smaller puzzles simply worked.`}
      </Text>
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 14 }}>Is it a rule or a memory? Test it.</Text>
      <Text style={[styles.body, { color: c.soft }]}>
        Each tap mixes the discs up in a new way and lets it play. It has never been shown the answer for these positions.
      </Text>
      <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
        {[3, 4, 5, 6, 7, 8].map((n) => <Button key={n} c={c} main title={`${n} discs`} onPress={() => tryScrambled(n)} />)}
      </View>
    </View>
  );
}

function Settings({ t, c }) {
  const [draft, setDraft] = useState(DEFAULTS);
  return (
    <View style={styles.block}>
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
                <Text style={{ color: c.ink, fontSize: 15 }}>Run {i + 1}, start {r.seed}: {changed.join(', ') || 'standard settings'}</Text>
                <View style={{ height: 12, borderRadius: 6, marginVertical: 5, backgroundColor: r.reached ? c.circles : c.best, width: `${r.attempts / most * 100}%` }} />
                <Text style={{ color: c.soft, fontSize: 14 }}>{r.reached ? `Stopped after ${r.attempts} attempts, still on ${r.reached} ${r.reached === 1 ? 'disc' : 'discs'}` : `Finished in ${r.attempts} attempts, ${Math.floor(r.fifty * 1000) / 10}% best moves on 50 discs`}</Text>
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
  const ended = view.done && !view.replaying;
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
                <View key={s} accessibilityLabel={`${s} discs ${passed ? 'learned' : now ? 'in progress' : 'not started'}`}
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
              {view.test ? `Test from a mixed-up start, ${view.size} discs` : `${view.replaying ? 'Replay, attempt' : view.kind === 'practice' ? 'Practice after attempt' : 'Attempt'} ${view.attempt}`}
            </Text>
            <Text style={{ color: c.soft, fontSize: 15 }}>
              {view.moves} {view.moves === 1 ? 'move' : 'moves'}{view.kind === 'attempt' ? ` (fewest possible ${view.fewest})` : ''}
            </Text>
          </View>
          <Text accessibilityLiveRegion="polite" style={{ color: view.outcome ? c[view.outcome] : c.ink, fontSize: 16, lineHeight: 22, minHeight: 44, marginTop: 4, fontWeight: view.outcome ? '700' : '400' }}>
            {whatHappened(view)}
          </Text>
          <View style={styles.buttons}>
            <Button c={c} main grow title={t.playing ? 'Pause' : 'Play'} disabled={ended} onPress={() => t.setPlaying(!t.playing)} />
            <Button c={c} grow title="One move" disabled={ended} onPress={t.step} />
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
            <Text style={{ color: c.ink, fontSize: 16, flex: 1 }}>Also show the practice between attempts</Text>
          </Pressable>
        </View>

        {view.done && <Finished done={view.done} c={c} tryScrambled={actions.tryScrambled} />}
        {view.kind === 'attempt' && <Inside view={view} c={c} width={width} />}
        <Weights view={view} c={c} width={width} />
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
  finished: { marginHorizontal: 16, marginTop: 18, padding: 16, borderRadius: 14 },
});
