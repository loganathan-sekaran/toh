// The picture of each puzzle. A board gets the current `view` and draws its position.
import { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, Text, View } from 'react-native';
import { hanoi } from './core/hanoi';

const PEGS = ['A', 'B', 'C'];
const DISCS = ['#f2c230', '#ef8a2b', '#e2513b', '#d13f7c', '#8f56c4', '#4a72d9', '#2ba6c9', '#58b368'];
const boardHeight = (width) => Math.round(Math.min(330, Math.max(230, width * 0.62)));

// A piece that glides to wherever it is told to be: up to `lift`, across, and down.
function Token({ label, color, x, y, width, height, lit, lift, delay, jump }) {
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
    if (lift === from.y && lift === y) { go({ x, y }, 0.78).start(); return; } // nothing to lift over
    Animated.sequence([
      go({ x: from.x, y: lift }, 0.24), go({ x, y: lift }, 0.3), go({ x, y }, 0.24),
    ]).start();
  }, [x, y, width, delay, jump, lift, pos]);
  return (
    <Animated.View style={[styles.token, { width, height, borderRadius: height / 2, backgroundColor: color,
      left: pos.x, top: pos.y, borderColor: lit ? '#ffffff' : 'rgba(0,0,0,0.18)' }]}>
      <Text style={[styles.tokenText, { fontSize: Math.min(15, height * 0.68), lineHeight: height - 3 }]}>{label}</Text>
    </Animated.View>
  );
}

const NotAllowed = ({ left }) => (
  <View style={[styles.refused, { left }]}><Text style={styles.refusedText}>Not allowed</Text></View>
);

// A `low` board leaves less room around the pieces, so that they stay large enough to read.
const isLow = (height) => height < 170;

function HanoiBoard({ view, c, width, height = boardHeight(width) }) {
  const { position, size, delay, last } = view;
  const low = isLow(height), foot = low ? 30 : 40, over = low ? 12 : 22, base = height - foot, column = width / 3;
  const thick = Math.min(30, (base - (low ? 22 : 74)) / size);
  const count = [0, 0, 0];
  const discs = position.map((peg, i) => {
    const number = size - i, w = column * (0.3 + 0.56 * (size === 1 ? 0.6 : (number - 1) / (size - 1)));
    const level = count[peg]++;
    return { number, w, x: column * (peg + 0.5) - w / 2, y: base - thick * (level + 1) };
  });
  const refused = last && !last.next && !view.outcome ? hanoi.moves[last.move] : null;
  return (
    <View style={{ height, width, backgroundColor: c.board }} accessible accessibilityRole="image"
      accessibilityLabel={`Discs, largest first, on pegs ${position.map((p) => PEGS[p]).join(' ')}`}>
      {PEGS.map((name, p) => (
        <View key={name} pointerEvents="none" style={StyleSheet.absoluteFill}>
          <View style={{ position: 'absolute', left: column * (p + 0.5) - 5, width: 10, top: base - thick * size - over,
            bottom: foot, backgroundColor: c.wood, borderTopLeftRadius: 5, borderTopRightRadius: 5 }} />
          <Text style={[styles.caption, { left: column * p, width: column, top: base + 13, color: c.onBoard }]}>
            {name}{p === 2 ? ' (goal)' : ''}
          </Text>
        </View>
      ))}
      <View style={{ position: 'absolute', left: 5, right: 5, top: base, height: 10, borderRadius: 5, backgroundColor: c.wood }} />
      {discs.map((d) => (
        <Token key={`${size}-${d.number}`} label={d.number} color={DISCS[d.number - 1]} x={d.x} y={d.y} width={d.w} height={thick - 2}
          lit={last && last.next && last.position[size - d.number] !== last.next[size - d.number]}
          lift={Math.max(4, base - thick * size - over - thick)} delay={delay} jump={view.jump} />
      ))}
      {refused && <NotAllowed left={column * (refused[1] + 0.5) - 48} />}
    </View>
  );
}

const WHO = [['Farmer', '#f2c230'], ['Wolf', '#b9a3e0'], ['Goat', '#f4d9b8'], ['Cabbage', '#8fd08a']];

function RiverBoard({ view, c, width, height = boardHeight(width) }) {
  const { position, delay, last } = view;
  const low = isLow(height), base = height - (low ? 26 : 40);
  const chipW = Math.min(118, width * 0.29), row = (base - (low ? 6 : 20)) / 4, chipH = low ? row - 3 : Math.min(38, (base - 26) / 4 - 8);
  const centre = [width * 0.19, width * 0.81];
  return (
    <View style={{ height, width, backgroundColor: c.board }} accessible accessibilityRole="image"
      accessibilityLabel={WHO.map(([name], i) => `${name} on the ${position[i] ? 'far' : 'near'} bank`).join(', ')}>
      <View style={{ position: 'absolute', left: '38%', width: '24%', top: 0, bottom: 0, backgroundColor: '#2f8fbd' }} />
      <Text style={[styles.caption, { left: '38%', width: '24%', top: base + (low ? 4 : 13), color: '#ffffff' }]}>River</Text>
      {['Near bank', 'Far bank (goal)'].map((name, bank) => (
        <Text key={name} style={[styles.caption, { left: centre[bank] - width * 0.19, width: width * 0.38, top: base + (low ? 4 : 13), color: c.onBoard }]}>{name}</Text>
      ))}
      {WHO.map(([name, color], i) => {
        const y = (low ? 5 : 14) + i * row;
        return (
          <Token key={name} label={name} color={color} x={centre[position[i]] - chipW / 2} y={y} width={chipW} height={chipH}
            lit={last && last.next && last.position[i] !== last.next[i]} lift={y} delay={delay} jump={view.jump} />
        );
      })}
      {last && !last.next && !view.outcome && <NotAllowed left={width / 2 - 48} />}
    </View>
  );
}

export const BOARDS = { hanoi: HanoiBoard, river: RiverBoard };

const styles = StyleSheet.create({
  token: { position: 'absolute', borderWidth: 1.5, alignItems: 'center', justifyContent: 'center' },
  tokenText: { color: '#1b1b1b', fontWeight: '800' },
  caption: { position: 'absolute', textAlign: 'center', fontSize: 14, fontWeight: '700' },
  refused: { position: 'absolute', top: 8, width: 96, borderRadius: 8, backgroundColor: '#c03a3a', paddingVertical: 4 },
  refusedText: { color: '#ffffff', textAlign: 'center', fontSize: 14, fontWeight: '700' },
});
