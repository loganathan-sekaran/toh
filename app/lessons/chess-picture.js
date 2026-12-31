import { ReadPage } from '../ReadAloud';
import { listWords, sentences } from '../core/pageWords';
import { useEffect, useMemo, useRef, useState } from 'react';
import { AccessibilityInfo, Pressable, ScrollView, Text, View } from 'react-native';
import { ChessBoard, PIECE_NAMES, Piece } from '../ChessBoard';
import { Chess, BLACK, QUEEN, WHITE, nameOf, read } from '../core/chess';
import { think, trained, worth } from '../core/chess-learner';
import { POINTS } from '../core/journey';
import { Mascot } from '../Mascot';
import { Prop } from '../Prop';
import { Button, Heading, Segments, Slider } from '../ui';
import { useJourney } from '../useJourney';
import { useName } from '../useName';
import { sound } from '../sounds';

// The board of the last practice game, at its end or wherever the slider below stands.
export function Stage({ sim, size }) {
  const at = sim.look === undefined || sim.lookIn !== sim.steps ? sim.moves.length : sim.look;
  const game = useMemo(() => { const g = new Chess(); for (const m of sim.moves.slice(0, at)) g.play(m); return g; }, [sim.moves, at]);
  return <ChessBoard board={game.board} size={size} last={at ? sim.moves[at - 1] : null} label={`A chess board: ${sim.steps ? `game ${sim.steps}, after ${at} half moves` : 'the start'}`} />;
}

const BOOK = [1, 3, 3, 5, 9];
export function Watch({ sim, c, show }) {
  const v = sim.pieces(), top = Math.max(1e-9, ...v), at = sim.lookIn === sim.steps ? sim.look : sim.moves.length;
  return (
    <View>
      {sim.moves.length > 1 && (
        <View style={{ marginTop: 14 }}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Look through game {sim.steps}</Text>
          <Text style={{ color: c.soft, fontSize: 14 }}>{at === 0 ? 'The start' : `Half move ${at} of ${sim.moves.length}`}{sim.exam === null ? '' : `. An exam: it plays ${sim.exam === WHITE ? 'white' : 'black'}, the other side moves at random`}</Text>
          <Slider c={c} label="Move of the game" text={`half move ${at}`} count={sim.moves.length + 1} value={at} onChange={(k) => { sim.look = k; sim.lookIn = sim.steps; show(); }} />
        </View>
      )}
      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', marginTop: 14 }}>What it thinks each piece is worth</Text>
      {v.map((x, i) => (
        <View key={i} style={{ flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 4 }} accessible accessibilityLabel={`${PIECE_NAMES[i + 1]}: ${sim.steps ? (9 * x / top).toFixed(1) : 0}. In chess books: ${BOOK[i]}`}>
          <View style={{ borderRadius: 6, backgroundColor: '#57a8a1' }}><Piece piece={i + 1} size={34} /></View>
          <View style={{ flex: 1, height: 14, borderRadius: 7, backgroundColor: c.panel }}><View style={{ height: 14, borderRadius: 7, backgroundColor: c.best, width: `${Math.max(0, 100 * x / top)}%` }} /></View>
          <Text style={{ width: 40, textAlign: 'right', color: c.ink, fontSize: 16, fontWeight: '800' }}>{sim.steps ? Math.max(-99, 9 * x / top).toFixed(1) : '0'}</Text>
        </View>
      ))}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Its best piece is set to 9. Chess books say 1, 3, 3, 5 and 9. Its own values can differ, because they fit the way it plays: a pawn is worth little to someone who never brings one to the end of the board.</Text>
    </View>
  );
}

// Where each kind of piece is worth most, according to the player with 40,000 games.
export function Scores({ sim, settings, c, width }) {
  const [kind, setKind] = useState(2), mine = settings.model === 'places' && sim.steps > 0, [whose, setWhose] = useState('trained');
  const w = useMemo(() => trained(40000), []), used = whose === 'mine' && mine ? sim.w : w, cell = Math.floor(Math.min(width - 32, 280) / 8);
  const squares = Array.from({ length: 64 }, (_, i) => 16 * (i >> 3) + (i & 7)), on = (sq) => kind !== 1 || (sq > 15 && sq < 112), values = squares.filter(on).map((sq) => used[(kind << 7) | sq]), low = Math.min(...values), high = Math.max(...values);
  return (
    <View style={{ marginTop: 24 }}>
      <Heading c={c}>Where pieces like to stand</Heading>
      <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The strongest player under Play has a number for every square. The darker the square, the more that piece is worth there. White starts at the bottom.</Text>
      {mine && <View style={{ marginHorizontal: -16 }}><Segments options={{ trained: '40,000 games', mine: 'The one you train' }} value={whose} onChange={setWhose} c={c} /></View>}
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginVertical: 8 }}>
        {[1, 2, 3, 4, 5, 6].map((k) => <Pressable key={k} onPress={() => setKind(k)} accessibilityRole="button" aria-pressed={k === kind} accessibilityLabel={PIECE_NAMES[k]} style={{ width: 48, height: 48, borderRadius: 12, alignItems: 'center', justifyContent: 'center', backgroundColor: k === kind ? '#ffc93c' : '#57a8a1' }}><Piece piece={k + 8} size={38} /></Pressable>)}
      </View>
      <View accessible accessibilityRole="image" accessibilityLabel={`The worth of a ${PIECE_NAMES[kind]} on each square`} style={{ alignSelf: 'center' }}>
        {[0, 1, 2, 3, 4, 5, 6, 7].map((y) => <View key={y} style={{ flexDirection: 'row' }}>{[0, 1, 2, 3, 4, 5, 6, 7].map((x) => { const sq = 16 * y + x; return <View key={x} style={{ width: cell, height: cell, borderWidth: 0.5, borderColor: c.page, backgroundColor: c.panel }}>{on(sq) && <View style={{ flex: 1, backgroundColor: c.accent, opacity: 0.04 + 0.9 * (used[(kind << 7) | sq] - low) / Math.max(1e-9, high - low) }} />}</View>; })}</View>)}
      </View>
    </View>
  );
}

// ---- Play against it.
const TRAINED_ON = 'These players learned by the same method as the one under Watch, from nothing but the rules and the results of their own games. They were trained on a computer before the app was made. Only "The one you are training" learned on this device.';
const LEVELS = [
  { key: 'random', name: 'It has never played', about: 'Moves at random.' },
  { key: '1000', name: 'After 1,000 games', about: 'Has found out that the queen matters, and not much else.' },
  { key: '5000', name: 'After 5,000 games', about: 'Always beats a random player, but gives knights away.' },
  { key: '40000', name: 'After 40,000 games', about: 'Knows what every piece is worth, and where it likes to stand.' },
  { key: 'ahead', name: 'The same, and thinks further', about: 'Looks at your answers, and its own to those, before it moves.' },
];

export function Test({ sim, c, width }) {
  const { learned } = useJourney(), { hi } = useName();
  const [level, setLevel] = useState('1000'), [side, setSide] = useState(WHITE), [, draw] = useState(0);
  const [picked, setPicked] = useState(null), [asking, setAsking] = useState(null), [thinking, setThinking] = useState(false), [choosing, setChoosing] = useState(true);
  const box = useRef(null), alive = useRef(true), timer = useRef(null);
  if (!box.current) box.current = { game: new Chess(), paid: false };
  const { game } = box.current, legal = useMemo(() => game.moves(), [game, game.past.length]), end = useMemo(() => game.ending(legal), [legal]);
  const levels = sim.steps ? [...LEVELS, { key: 'mine', name: 'The one you are training', about: `It has played ${sim.steps} ${sim.steps === 1 ? 'game' : 'games'}.` }] : LEVELS;
  const redraw = () => draw((n) => n + 1);
  useEffect(() => { alive.current = true; return () => { alive.current = false; clearTimeout(timer.current); }; }, []);

  const numbers = () => (level === 'mine' ? sim.w : level === 'random' ? null : trained(level === 'ahead' ? 40000 : Number(level)));
  const mine = game.turn === side && !end;
  // Its answer, a moment later, so that your own move is drawn first.
  useEffect(() => {
    if (choosing || end || game.turn === side) return undefined;
    setThinking(true);
    timer.current = setTimeout(() => {
      const w = numbers(), all = game.moves(), move = w ? think(game, w, Math.random, level === 'ahead' ? 2 : 0).move : all[Math.floor(Math.random() * all.length)];
      if (!alive.current) return;
      const { from, to } = read(move), p = game.board[from];
      game.play(move); setThinking(false); redraw();
      AccessibilityInfo.announceForAccessibility(`It moved its ${PIECE_NAMES[p & 7]} from ${nameOf(from)} to ${nameOf(to)}.${game.inCheck() ? ' Check.' : ''}`);
    }, 450);
    return () => { clearTimeout(timer.current); setThinking(false); };
  }, [game, game.past.length, choosing, side]);
  const won = end && end.winner === side;
  // a piece set down or taken, and the end of the game
  const count = useRef(game.past.length);
  useEffect(() => {
    const more = game.past.length > count.current;
    count.current = game.past.length;
    if (!more) return;
    if (end) sound(won ? 'perfect' : 'again'); else sound(game.past[game.past.length - 1][1] ? 'take' : 'move');
  }, [game, game.past.length]);
  useEffect(() => { if (won && !box.current.paid) { box.current.paid = true; learned(POINTS.training, 'chess-won'); } }, [won]);

  const begin = (as) => { clearTimeout(timer.current); box.current = { game: new Chess(), paid: false }; setSide(as); setPicked(null); setAsking(null); setChoosing(false); redraw(); };
  const play = (move) => { game.play(move); setPicked(null); setAsking(null); redraw(); };
  const targets = picked === null ? [] : legal.filter((m) => read(m).from === picked).map((m) => read(m).to);
  const press = (sq) => {
    if (!mine || asking) return;
    const p = game.board[sq];
    if (p && (p & 8) === side) { setPicked(sq === picked ? null : sq); return; }
    const found = legal.filter((m) => read(m).from === picked && read(m).to === sq);
    if (found.length > 1) setAsking(found); else if (found.length === 1) play(found[0]); else setPicked(null);
  };
  const undo = () => { clearTimeout(timer.current); do game.back(); while (game.past.length && game.turn !== side); setPicked(null); setAsking(null); redraw(); };
  const canUndo = game.past.length >= (side === WHITE ? 2 : 3) || (!!end && game.past.length > 1);
  const size = Math.min(width - 24, 420), check = game.inCheck() ? game.kings[game.turn ? 1 : 0] : null;
  const w = level === 'random' ? null : numbers(), chance = w ? 1 / (1 + Math.exp((side === WHITE ? 1 : -1) * worth(game, w))) : null;

  if (choosing) {
    return (
      <ScrollView style={{ flex: 1 }} contentContainerStyle={{ paddingHorizontal: 16, paddingTop: 10, paddingBottom: 16 }}>
        <ReadPage c={c} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => listWords(hi('Who do you want to play against?'), null, [...levels.map((l) => ({ name: l.name, note: l.about })), { name: TRAINED_ON }])} />
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Mascot pose="point" size={84} /><Text style={{ flex: 1, color: c.ink, fontSize: 20, lineHeight: 26, fontWeight: '800' }}>{hi('Who do you want to play against?')}</Text></View>
        <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 10 }}>
          {levels.map((l) => {
            const on = l.key === level;
            return (
              <Pressable key={l.key} onPress={() => setLevel(l.key)} role="radio" aria-checked={on} style={{ borderRadius: 12, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: on ? c.panel : 'transparent', paddingHorizontal: 12, paddingVertical: 9 }}>
                <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{l.name}{on ? '  ✓' : ''}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{l.about}</Text>
              </Pressable>
            );
          })}
        </View>
        <View style={{ flexDirection: 'row', gap: 8, marginTop: 14 }}>
          <Button c={c} main grow title="I play white" onPress={() => begin(WHITE)} />
          <Button c={c} grow title="I play black" onPress={() => begin(BLACK)} />
        </View>
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 12 }}>{TRAINED_ON}</Text>
      </ScrollView>
    );
  }
  // how the game stands, in words
  const stands = end ? (won ? hi('You won!') + ' Checkmate.' : end.winner !== null ? `Checkmate. ${hi('It won this time.')}` : `A draw: ${end.how}.`) : asking ? 'What should your pawn become?' : !mine ? 'It is thinking.' : check !== null ? 'Check! Your king is attacked.' : picked === null ? `${hi('Your move.')} Tap a piece.` : targets.length ? 'Tap where it should go.' : 'This piece cannot move now.', odds = chance !== null && !end ? `It gives itself a chance of ${Math.round(100 * chance)}%.` : null;
  return (
    <ScrollView style={{ flex: 1 }} contentContainerStyle={{ paddingHorizontal: 12, paddingTop: 8, paddingBottom: 16 }}>
      <ReadPage c={c} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => sentences(stands, odds)} />
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, minHeight: 64 }}>
        {won ? <Prop name="trophy" size={64} /> : <Mascot pose={end ? (end.winner === null ? 'think' : 'oops') : mine ? 'point' : 'think'} size={60} />}
        <View style={{ flex: 1 }}>
          <Text accessibilityLiveRegion="polite" style={{ color: won ? c.best : c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>
            {stands}
          </Text>
          {odds !== null && <Text style={{ color: c.soft, fontSize: 14 }}>{odds}</Text>}
        </View>
      </View>
      {asking && (
        <View style={{ flexDirection: 'row', justifyContent: 'center', gap: 8, marginBottom: 6 }}>
          {asking.map((m) => <Pressable key={m} onPress={() => play(m)} accessibilityRole="button" accessibilityLabel={PIECE_NAMES[read(m).into]} style={{ width: 60, height: 60, borderRadius: 12, alignItems: 'center', justifyContent: 'center', backgroundColor: read(m).into === QUEEN ? '#ffc93c' : '#57a8a1' }}><Piece piece={read(m).into + side} size={50} /></Pressable>)}
        </View>
      )}
      <ChessBoard board={game.board} size={size} last={game.past.length ? game.past[game.past.length - 1][0] : null} picked={picked} targets={targets} check={check} flipped={side === BLACK} onPress={press} />
      <View style={{ flexDirection: 'row', gap: 8, marginTop: 10 }}>
        <Button c={c} grow title="Take back" disabled={!canUndo || thinking} onPress={undo} />
        <Button c={c} main={!!end} grow title="New game" onPress={() => setChoosing(true)} />
      </View>
    </ScrollView>
  );
}
