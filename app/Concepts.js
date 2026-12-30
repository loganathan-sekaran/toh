// A narrated walk through the ideas a lesson uses. Each idea has a moving picture, is read
// aloud, and shows the same words as a caption. It plays through by itself and can be
// paused, stepped, or muted.
import { useBusy, useTouring } from './calm';
import { useSpot } from './spots';
import { useContext, useEffect, useMemo, useRef, useState } from 'react';
import { AccessibilityInfo, Animated, AppState, Easing, Image, PanResponder, Platform, Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { canSpeak, hush, say } from './narrator';
import { RATES, spotAt, stopBeside, stopsOf, wordAt } from './core/voices';
import { captionLook } from './core/captions';
import { CaptionBox, edgeOf } from './CaptionLook';
import { followAll } from './core/pace';
import { sound as playSound } from './sounds';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { Button } from './ui';
import { GROUPS } from './Plot';
import { Icon, OnScreen } from './Mascot';
import { Player } from './Player';
import { Prop } from './Prop';
import { WideFrame } from './Shell';
import { Stage } from './Stage';
import { scenesFor } from './scenes';
import { MODELS } from './models';
import { placeOf } from './core/journey';
import { isSmall, speedOf, spoken } from './classes';
import { CONCEPTS } from './concepts';
import { useName } from './useName';
import { useWay } from './useWay';

const ORANGE = '#ef8a2b';

// One clock for every picture: runs from 0 to 1 and starts again.
function useClock(running, ms = 4200) {
  const clock = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    if (!running) return undefined; // nothing moves while nobody is looking
    const loop = Animated.loop(Animated.timing(clock, { toValue: 1, duration: ms, easing: Easing.linear, useNativeDriver: false }));
    loop.start();
    return () => loop.stop();
  }, [clock, ms, running]);
  return clock;
}
// Fully on around `at`, off elsewhere.
const pulse = (clock, at, width = 0.12) => clock.interpolate({
  inputRange: [Math.max(0, at - width), at, Math.min(1, at + width)].map((v, i) => v + i * 1e-4), outputRange: [0, 1, 0], extrapolate: 'clamp',
});

function Flow({ boxes, backwards, clock, c }) {
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'center', gap: 4 }}>
      {boxes.map((label, i) => {
        const order = backwards ? boxes.length - 1 - i : i, at = 0.1 + 0.8 * order / (boxes.length - 1);
        return (
          <View key={i} style={{ flexDirection: 'row', alignItems: 'center', gap: 4 }}>
            <View style={{ minWidth: 50, height: 50, borderRadius: 12, backgroundColor: c.panel, alignItems: 'center', justifyContent: 'center', overflow: 'hidden' }}>
              <Animated.View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: backwards ? ORANGE : c.best, opacity: pulse(clock, at) }} />
              <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', paddingHorizontal: 6 }}>{label}</Text>
            </View>
            {i < boxes.length - 1 && <Text style={{ color: c.soft, fontSize: 16 }}>{backwards ? '‹' : '›'}</Text>}
          </View>
        );
      })}
    </View>
  );
}

function Bars({ labels, from, to, clock, c }) {
  return (
    <View style={{ gap: 8, alignSelf: 'stretch' }}>
      {labels.map((label, i) => (
        <View key={label}>
          <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700' }}>{label}</Text>
          <View style={{ height: 14, borderRadius: 7, backgroundColor: c.panel, marginTop: 2 }}>
            <Animated.View style={{ height: 14, borderRadius: 7, backgroundColor: c.accent,
              width: clock.interpolate({ inputRange: [0, 0.15, 0.6, 1], outputRange: [from[i], from[i], to[i], to[i]].map((v) => `${Math.max(3, v * 100)}%`) }) }} />
          </View>
        </View>
      ))}
    </View>
  );
}

const SEVEN = ['00000000', '01111110', '00000110', '00001100', '00011000', '00110000', '00110000', '00000000'];
function Grid({ mode, clock, c }) {
  const cell = 13, size = cell * 8;
  // The path a window takes: across two rows of the picture, then back to the start.
  const stops = mode === 'blocks' ? [[0, 0], [2, 0], [4, 0], [6, 0], [6, 2], [4, 2], [2, 2], [0, 2]] : [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [5, 2], [4, 2], [3, 2], [2, 2], [1, 2], [0, 2]];
  const times = stops.map((_, i) => i / (stops.length - 1));
  const side = mode === 'window' ? 3 : mode === 'blocks' ? 2 : 1;
  return (
    <Animated.View style={{ width: size, height: size, backgroundColor: '#ffffff', borderRadius: 4,
      transform: [{ translateX: mode === 'nudge' ? clock.interpolate({ inputRange: [0, 0.3, 0.5, 0.8, 1], outputRange: [0, 0, cell, cell, 0] }) : 0 }] }}>
      {SEVEN.map((row, i) => (
        <View key={i} style={{ flexDirection: 'row' }}>
          {[...row].map((v, j) => <View key={j} style={{ width: cell, height: cell, backgroundColor: v === '1' ? '#12282c' : '#ffffff' }} />)}
        </View>
      ))}
      {mode !== 'nudge' && (
        <Animated.View style={{ position: 'absolute', width: cell * side, height: cell * side, borderWidth: 3, borderColor: ORANGE, borderRadius: 3,
          left: clock.interpolate({ inputRange: times, outputRange: stops.map((s) => s[0] * cell) }),
          top: clock.interpolate({ inputRange: times, outputRange: stops.map((s) => (s[1] + 1) * cell) }) }} />
      )}
    </Animated.View>
  );
}

function Cards({ count, clock, c }) {
  const picked = Math.floor(count * 0.6);
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6, justifyContent: 'center', maxWidth: 260 }}>
      {Array.from({ length: count }, (_, i) => (
        <View key={i} style={{ width: 34, height: 26, borderRadius: 6, backgroundColor: c.panel, overflow: 'hidden' }}>
          <Animated.View style={{ flex: 1, backgroundColor: i === picked ? c.best : c.accent, opacity: i === picked ? pulse(clock, 0.75, 0.2) : pulse(clock, 0.05 + 0.5 * i / count, 0.08) }} />
        </View>
      ))}
    </View>
  );
}

// Dots on a square. `dots`: [x, y, group]. `line`: [slope, height] at the start and at the
// end. `movers`: [from, to, group], bigger marks that travel.
function Dots({ dots = [], line, movers = [], clock, c }) {
  const S = 132, px = (v) => (v + 1) / 2 * S, turn = (from, to) => clock.interpolate({ inputRange: [0, 0.15, 0.65, 1], outputRange: [from, from, to, to] });
  return (
    <View style={{ width: S * 1.5, height: S, borderRadius: 8, backgroundColor: c.panel, overflow: 'hidden' }}>
      {line && (
        <Animated.View style={{ position: 'absolute', left: -S * 0.75, width: S * 3, height: 3, top: S / 2 - 1.5, backgroundColor: c.ink,
          transform: [{ translateY: turn(-line[0][1] * S / 2, -line[1][1] * S / 2) }, { rotate: turn(`${-Math.atan(line[0][0] / 1.5)}rad`, `${-Math.atan(line[1][0] / 1.5)}rad`) }] }} />
      )}
      {dots.map(([x, y, group = 0], i) => <View key={i} style={{ position: 'absolute', left: px(x) * 1.5 - 5, top: S - px(y) - 5, width: 10, height: 10, borderRadius: 5, backgroundColor: GROUPS[group] }} />)}
      {movers.map(([from, to, group = 1], i) => (
        <Animated.View key={`m${i}`} style={{ position: 'absolute', width: 18, height: 18, borderRadius: 9, borderWidth: 3, borderColor: c.ink, backgroundColor: GROUPS[group],
          left: turn(px(from[0]) * 1.5 - 9, px(to[0]) * 1.5 - 9), top: turn(S - px(from[1]) - 9, S - px(to[1]) - 9) }} />
      ))}
    </View>
  );
}

// Words in a row, each glowing by its weight from 0 to 1. `tags` go below them.
function Words({ words, weights, tags, clock, c }) {
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'center', gap: 6 }}>
      {words.map((word, i) => (
        <View key={i} style={{ alignItems: 'center' }}>
          <View style={{ borderRadius: 8, backgroundColor: c.panel, overflow: 'hidden', paddingHorizontal: 9, paddingVertical: 7 }}>
            <Animated.View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: ORANGE, opacity: clock.interpolate({ inputRange: [0, 0.2, 0.5, 1], outputRange: [0, 0, weights[i] * 0.8, weights[i] * 0.8] }) }} />
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{word}</Text>
          </View>
          {tags && <Text style={{ color: c.soft, fontSize: 13, marginTop: 2 }}>{tags[i]}</Text>}
        </View>
      ))}
    </View>
  );
}

// Big little pictures, each hopping in its turn.
function Row({ items, clock }) {
  return (
    <View style={{ flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'center', gap: 14 }}>
      {items.map((item, i) => {
        const up = pulse(clock, 0.1 + 0.8 * i / Math.max(1, items.length - 1), 0.1);
        return <Animated.Text key={i} style={{ color: '#ef8a2b', fontWeight: '800', fontSize: item.length > 6 ? 27 : 46, lineHeight: item.length > 6 ? 40 : 60, transform: [{ translateY: up.interpolate({ inputRange: [0, 1], outputRange: [0, -10] }) }, { scale: up.interpolate({ inputRange: [0, 1], outputRange: [1, 1.18] }) }] }}>{item}</Animated.Text>;
      })}
    </View>
  );
}
const Big = ({ name }) => <Prop name={name} size={170} rounds={6} />;

const PICTURES = { flow: Flow, bars: Bars, grid: Grid, cards: Cards, dots: Dots, words: Words, row: Row, prop: Big };

// What he is saying, over the scene like the words under a film: the title, and then one sentence
// at a time, with the word being said marked. `whole` shows all the words of the idea instead, to
// read them in peace. Only this piece is drawn again for each word. `listen` is given a function that
// takes the place in the spoken text, and whether the voice named the word itself.
function Caption({ concept, greeting, c, small, easy, listen, whole, wide, foot, side, right, hidden, again }) {
  const [spot, setSpot] = useState(null), { term, say: words, see } = concept, [{ caption }] = useStored('settings'), look = captionLook(caption, c.pop);
  // when he has finished, the last sentence stays
  useEffect(() => { setSpot(null); listen.current = (next) => { if (next) setSpot(next); if (listen.also) listen.also(next); }; return () => { listen.current = null; }; }, [concept]);
  // the spoken text ends with these words, and the title comes right before them
  const at = spot ? spot.index - (spot.length - words.length) : -1;
  const { word, sentence } = at >= 0 ? spotAt(words, at) : {}, said = spot && spot.exact ? word : null;
  const pieces = (from, to, shade) => {
    const cuts = [...new Set([from, to, ...(sentence || []), ...(said || [])])].filter((i) => i >= from && i <= to).sort((x, y) => x - y);
    return cuts.slice(0, -1).map((i, k) => {
      const loud = said && look.word && i === said[0], near = sentence && i >= sentence[0] && i < sentence[1] && (look.sentence || (shade && { backgroundColor: c.line }));
      return <Text key={i} style={loud ? look.word : near || (shade ? null : edgeOf(look))}>{words.slice(i, cuts[k + 1])}</Text>;
    });
  };
  if (whole) {
    return (
      <View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: c.page }}>
        <ScrollView contentContainerStyle={{ paddingLeft: 16 + side, paddingRight: 16 + right, paddingTop: 64, paddingBottom: foot + 16, width: '100%', maxWidth: 760 + side, alignSelf: 'center' }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: small ? 25 : 20, lineHeight: small ? 31 : 25, fontWeight: '800' }}>{term}</Text>
          <Text style={{ color: c.ink, fontSize: small ? 22 : easy ? 18 : 17, lineHeight: small ? 31 : easy ? 26 : 25, marginTop: 4 }}>{pieces(0, words.length, true)}</Text>
          {!!see && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Where to see it: {see}</Text>}
        </ScrollView>
      </View>
    );
  }
  const size = small ? 25 : wide ? 21 : 20;
  return (
    <View pointerEvents={hidden ? 'none' : 'box-none'} style={{ position: 'absolute', left: 12 + side, right: 12 + right, bottom: foot, opacity: hidden ? 0 : 1, alignItems: 'center' }}>
      {/* a tap on the words says the sentence again */}
      <Pressable onPress={again} disabled={hidden} accessibilityRole="button" accessibilityLabel="Say this sentence again" accessibilityHint={sentence ? words.slice(...sentence) : term} style={({ pressed }) => ({ opacity: pressed ? 0.75 : 1 })}>
      <CaptionBox look={look} size={size}>{(text) => (<>
        {!sentence && !!greeting && <Text style={[text, edgeOf(look), { fontSize: 16, lineHeight: 22 }]}>{greeting}</Text>}
        {sentence ? <Text style={text}>{pieces(...sentence)}</Text>
          : <Text accessibilityRole="header" style={[text, edgeOf(look), { fontSize: size + 5, lineHeight: size * 1.6, fontWeight: '800' }]}>{term}</Text>}
      </>)}</CaptionBox>
      </Pressable>
    </View>
  );
}

// Others can ask for a lesson to begin again, by its key: the end of the quiz does.
const restarts = new Set();
export const restart = (lesson) => restarts.forEach((tell) => tell(lesson));

const END_WAIT = 1500; // from the end of the last sentence to the offer of what comes next
const REPEAT_AFTER = 12; // letters into a sentence, about two words

// `mode` is how the walkthrough is running: 'tour' reads each idea and moves on by itself,
// 'step' reads the idea on screen and waits, 'paused' is silent.
export function Concepts({ lesson: name, c, active, onFinish, finish = 'Start', jump }) {
  const { called, hi } = useName(), way = useWay(), across = useWindowDimensions().width, lesson = way.key(name), concepts = CONCEPTS[lesson], small = isSmall(way.grade);
  // It opens where it was left: on that page, at that sentence. The place is kept with the journey.
  const trip = useJourney(), was = useRef(placeOf(trip.journey, lesson, concepts.length)).current;
  const [at, setAt] = useState(jump ? Math.min(jump.idea, concepts.length - 1) : was.idea);
  const [{ sound, voice, captions, rate: chose }, change] = useStored('settings'), rate = speedOf(chose, way.grade);
  const [mode, setMode] = useState('tour'), [ended, setEnded] = useState(false); // `ended`: he has read the last idea to its end
  // A lesson that was read to its end is kept as read: that opens its quiz (see core/flow.js).
  const [reads, keepReads] = useStored('reads');
  const markRead = () => { if (!reads.done[name]) keepReads((all) => ({ ...all, done: { ...all.done, [name]: true } })); };
  useEffect(() => { if (ended) markRead(); }, [ended]); // the button on the last page that leads on counts as well
  // What to do next is offered a moment later, at the bottom, where the caption was: the last scene stays in view.
  const [offer, setOffer] = useState(false);
  useEffect(() => { if (!ended) { setOffer(false); return undefined; } const wait = setTimeout(() => setOffer(true), END_WAIT); return () => clearTimeout(wait); }, [ended]);
  // Asked for with the player: { by } a sentence back (-1) or on (1), or the same one again (0), or { to } a sentence of the idea (-1 is its last).
  const wish = useRef(was.line > 0 && (!jump || jump.idea === was.idea) ? { to: was.line } : null), [asked, ask] = useState(0), bar = useRef(null);
  const [foreground, setForeground] = useState(true);
  // Whether this is really to be seen: its tab is the one shown, in the lesson that is open. A hidden
  // tab is not drawn again (see Keep in Shell.js), so `active` alone would stay true behind the quiz
  // or behind another lesson, and he would go on reading there.
  const controlsSpot = useSpot('lesson-controls');
  const seen = useContext(OnScreen), touring = useTouring(), running = active && seen && foreground && !touring; // the tour shows the controls: nothing is read behind it
  useBusy(!!running && mode !== 'paused' && !ended); // no celebration while a lesson is being read
  const clock = useClock(running);
  // On its side the scene fills the screen, and the controls lie over it. They go away while he
  // talks, and come back at a touch or when he stops. With a screen reader they always stay.
  const wide = useContext(WideFrame), [touched, touch] = useState(1), [whole, setWhole] = useState(false), [reader, setReader] = useState(false);
  useEffect(() => { AccessibilityInfo.isScreenReaderEnabled().then((on) => setReader(on && Platform.OS !== 'web')).catch(() => {}); }, []);
  const shown = !wide || touched > 0 || mode === 'paused' || whole || reader;
  useEffect(() => {
    if (!wide || !touched || !running || mode === 'paused' || whole) return undefined;
    const timer = setTimeout(() => touch(0), 4000);
    return () => clearTimeout(timer);
  }, [!wide, touched, running, mode, whole]);
  const wake = () => touch((n) => n + 1);
  const concept = concepts[at], Picture = PICTURES[concept.picture.kind], last = at === concepts.length - 1, scenes = scenesFor(concept.say);

  // Fall silent when the app is put in the background.
  useEffect(() => {
    const watch = AppState.addEventListener('change', (state) => setForeground(state === 'active'));
    return () => watch.remove();
  }, []);

  // Sent here from a bookmark or from "continue": go to that idea and wait there.
  useEffect(() => { if (jump) { const here = placeOf(trip.journey, lesson, concepts.length); if (here.idea === jump.idea && here.line > 0 && at !== jump.idea) wish.current = { to: here.line }; setAt(Math.min(jump.idea, concepts.length - 1)); setMode('step'); } }, [jump]);
  useEffect(() => { if (running) trip.heard(lesson, at); }, [at, running]);

  // How far the idea has been read: { key, text, index, done }. A pause, a look at another tab or
  // a change of voice goes on from there. Another idea starts at its beginning.
  const place = useRef(null), caption = useRef(null), stage = useRef(null);
  // Read the current idea aloud, then move on if touring. Without a voice, the caption
  // is given time to be read before moving on.
  useEffect(() => {
    if (!running) return undefined;
    // a title that ends in a question mark needs no full stop after it
    const text = spoken(`${called && at === 0 ? `${hi('Let us begin.')} ` : last && concepts.length > 1 ? 'The last idea. ' : ''}${concept.term}${/[?!.]$/.test(concept.term) ? '' : '.'} ${concept.say}`), key = `${lesson}-${at}`;
    const want = wish.current;
    let old = place.current, same = old && old.key === key && old.text === text;
    wish.current = null;
    if (want) {
      const stops = stopsOf(text, concept.say), now = !same ? 0 : old.done ? text.length : old.index, here = stopBeside(stops, now, 0);
      // "Sentence back" works like the same button of a music player: once he is into a sentence it begins
      // that sentence again, and only at its very beginning does it go to the one before. `by: 0` always repeats.
      const into = same && !old.done && now - here > REPEAT_AFTER;
      const to = 'by' in want ? (want.by === 0 || (want.by < 0 && into) ? here : stopBeside(stops, now, want.by)) : want.to < 0 ? stops[stops.length - 1] : stops[Math.min(want.to, stops.length - 1)];
      // before the first sentence comes the last one of the page before
      if (to === -1 && at > 0) { wish.current = { to: -1 }; setAt((i) => i - 1); return undefined; }
      if (to === null && !last) { setAt((i) => i + 1); return undefined; }
      old = place.current = { key, text, index: to === null ? text.length : Math.max(0, to), done: to === null }; same = true;
    }
    if (mode === 'paused' && !want) return undefined;
    setEnded(false);
    // paused in the moment between two ideas: on to the next one
    if (same && old.done && mode === 'tour' && !last) { setAt((i) => i + 1); return undefined; }
    const from = same && !old.done ? wordAt(text, old.index) : 0, rest = text.slice(from), perLetter = 75 * RATES.normal / (RATES[rate] || RATES.normal), readingTime = perLetter * rest.length;
    const show = (index, exact) => {
      if (caption.current) caption.current(index === null ? null : { index, exact, length: text.length });
      // the stage keeps the last picture when the idea has been read
      if (stage.current) stage.current(index === null ? concept.say.length : index - (text.length - concept.say.length));
    };
    let timer = null, ticker = null, over = false, shown = '';
    // Where he is in the text. He says it sentence by sentence, so that the marks and the scene change
    // when a sentence really begins. Within a sentence, the calls of the device are checked against the clock: see core/pace.js.
    const reading = followAll({ text, from, stops: stopsOf(text, concept.say), letter: perLetter, voice: sound && canSpeak ? `${voice}|${rate}` : 'silent' });
    const look = () => {
      const spot = over ? null : reading.at(Date.now()), now = spot && `${spot.index}${spot.exact}`;
      // aloud, the word is marked in any case: as the device calls it, or as near as the clock can tell
      if (spot && now !== shown) { shown = now; show(spot.index, spot.exact || (sound && canSpeak)); }
    };
    // paused: the sentence is marked, and he waits there
    if (mode === 'paused') { show(old.done ? null : from, false); return undefined; }
    const next = () => {
      if (over) return;
      over = true;
      place.current = { key, text, index: 0, done: true };
      trip.reread(lesson, at);
      clearTimeout(timer); clearInterval(ticker); show(null);
      if (mode === 'tour' && !last) timer = setTimeout(() => setAt((i) => i + 1), 700); else { setMode('paused'); if (last) { setEnded(true); trip.dropPlace(lesson); } }
    };
    if (want || from > 0) show(from, false); // the marks go there at once, and wait for the voice
    ticker = setInterval(look, 120);
    if (sound && canSpeak) {
      // Some devices have a speech engine but no voice installed, and never say they are
      // done. So a timer stands by, and waits much longer once speech is heard to start.
      const wait = (ms) => { clearTimeout(timer); timer = setTimeout(next, ms); };
      say(reading.says, { voice, rate }, {
        onStart: (k) => { if (!over) { reading.start(k, Date.now()); look(); wait(3 * readingTime + 8000); } },
        onDone: (k) => { if (!over) { reading.done(k, Date.now()); if (k === reading.says.length - 1) next(); } },
        onBoundary: (k, e) => { if (!over && e && Number.isFinite(e.charIndex)) { reading.call(k, e.charIndex, Date.now()); look(); } },
      });
      wait(readingTime + 4000);
    } else {
      // read in silence: each sentence is given its time
      let k = 0;
      const turn = () => { reading.start(k, Date.now()); look(); const time = perLetter * (reading.says[k].length + 1); k++; timer = setTimeout(k < reading.says.length ? turn : next, time); };
      turn();
    }
    return () => {
      if (!over) {
        const now = Date.now(), spot = reading.at(now);
        place.current = { key, text, index: spot ? spot.index : from, done: false };
        reading.stop(now);
      }
      over = true; clearTimeout(timer); clearInterval(ticker); hush();
    };
  }, [at, running, sound, mode, voice, rate, asked]);

  // a page turns, except for the first idea on opening the lesson
  const turned = useRef(at);
  useEffect(() => { if (turned.current !== at) { turned.current = at; setEnded(false); keep(at, 0); if (running) playSound('next'); } }, [at]);

  // Like a player: the next idea or sentence plays on if he is reading, and waits if he is paused.
  const sentence = (by) => { wish.current = { by }; ask((n) => n + 1); };
  const goTo = (idea, to) => { wish.current = { to }; setAt(idea); ask((n) => n + 1); };
  const startAgain = () => { setWhole(false); setMode('tour'); goTo(0, 0); };
  useEffect(() => { const tell = (key) => { if (key === lesson) startAgain(); }; restarts.add(tell); return () => restarts.delete(tell); }, [lesson]);
  // A lesson that was read to its end and then left begins again when the lesson is opened once more: it does
  // not stand at its last page saying that it is finished.
  const inView = !!active, wasInView = useRef(inView);
  useEffect(() => { if (inView && !wasInView.current && ended) startAgain(); wasInView.current = inView; }, [inView]);
  // The caption hears each word. The bar is told when a new sentence begins.
  // Written down only when it changes, not for every word.
  const kept = useRef(`${was.idea}-${was.line}`);
  const keep = (idea, line) => { if (!running || kept.current === `${idea}-${line}`) return; kept.current = `${idea}-${line}`; trip.keepPlace(lesson, idea, line); };
  caption.also = (spot) => {
    if (!bar.current || !spot) return;
    const stops = stopsOf(' '.repeat(Math.max(0, spot.length - concept.say.length)) + concept.say, concept.say);
    const line = stops.filter((i) => i <= spot.index).length - 1;
    bar.current(line);
    keep(at, line);
  };
  const pages = useMemo(() => concepts.map((k) => ({ name: k.term, stops: stopsOf(` ${k.say}`, k.say).length })), [concepts]);
  // A swipe to the side turns the page. (Not with a mouse, which marks text that way.)
  const turn = useRef(null), latestGo = useRef(null);
  if (!turn.current) {
    const sideways = (g) => Math.abs(g.dx) > 24 && Math.abs(g.dx) > 2.2 * Math.abs(g.dy), touch = Platform.OS !== 'web' || (typeof navigator !== 'undefined' && navigator.maxTouchPoints > 0);
    turn.current = PanResponder.create({ onMoveShouldSetPanResponderCapture: (e, g) => touch && sideways(g), onPanResponderTerminationRequest: () => false, onPanResponderRelease: (e, g) => { if (Math.abs(g.dx) > 55) latestGo.current(g.dx < 0 ? 1 : -1); } });
  }

  const go = (step) => { setAt((i) => Math.max(0, Math.min(concepts.length - 1, i + step))); };
  latestGo.current = go;
  const greeting = called && at === 0 ? hi('Let us begin.') : last && concepts.length > 1 ? 'The last idea.' : '', saved = trip.isMarked(lesson, at);
  // on the narrowest phones the buttons make room for the number of the idea
  const narrow = !wide && across < 350;
  const pill = { minHeight: 44, minWidth: narrow ? 44 : 48, paddingHorizontal: wide ? 12 : narrow ? 6 : 10, borderRadius: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 5, backgroundColor: wide && !whole ? c.page : c.panel }, label = { color: c.ink, fontSize: 14, fontWeight: '700' };
  const head = (
    <View ref={controlsSpot} collapsable={false} style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
      <View style={wide ? [pill, { flexShrink: 1 }] : { flexShrink: 1 }}><Text numberOfLines={1} style={{ color: wide ? c.ink : c.soft, fontSize: 14, fontWeight: '700' }}>{wide ? `${at + 1} of ${concepts.length}. ${concept.term}` : at > 0 || ended ? `${at + 1}/${concepts.length}` : `${at + 1} of ${concepts.length}`}</Text></View>
      <View style={{ flexDirection: 'row', gap: narrow ? 3 : 6 }}>
        {(at > 0 || ended) && <Pressable onPress={startAgain} accessibilityRole="button" accessibilityLabel="Start again from the beginning" style={pill}><Image source={MODELS.round_again[0]} style={{ width: 24, height: 24 / MODELS.round_again[1] }} accessibilityIgnoresInvertColors />{!!wide && <Text style={label}>Start again</Text>}</Pressable>}
        <Pressable onPress={() => setWhole(!whole)} role="switch" aria-checked={whole} accessibilityLabel="Show all the words" style={pill}><Text style={label}>{whole ? 'Scene' : 'Words'}</Text></Pressable>
        <Pressable onPress={() => trip.mark(lesson, at)} role="switch" aria-checked={saved} accessibilityLabel={`Bookmark this idea: ${concept.term}`} style={pill}>
          <Icon name="bookmark" size={22} style={{ opacity: saved ? 1 : 0.3 }} />
          {!!wide && <Text style={label}>{saved ? 'Saved' : 'Save'}</Text>}
        </Pressable>
        {/* the usual sign for captions, crossed out when they are off */}
        <Pressable onPress={() => change({ captions: !captions })} role="switch" aria-checked={captions} accessibilityLabel="Captions" style={pill}>
          <View style={{ borderWidth: 2, borderColor: captions ? c.accent : c.soft, backgroundColor: captions ? c.accent : 'transparent', borderRadius: 6, paddingHorizontal: 4 }}><Text style={{ color: captions ? c.onAccent : c.soft, fontSize: 13, lineHeight: 18, fontWeight: '800' }}>CC</Text></View>
          {!captions && <View pointerEvents="none" style={{ position: 'absolute', left: '50%', top: '50%', marginLeft: -17, marginTop: -1.5, width: 34, height: 3, borderRadius: 2, backgroundColor: c.soft, transform: [{ rotate: '-32deg' }] }} />}
        </Pressable>
        {/* without his voice the words are needed, so they come back with it off */}
        <Pressable onPress={() => change(sound ? { sound: false, captions: true } : { sound: true })} disabled={!canSpeak} role="switch" aria-checked={sound && canSpeak} accessibilityLabel="Voice" style={pill}>
          {wide ? <Text style={label}>{!canSpeak ? 'No voice' : sound ? 'Voice on' : 'Voice off'}</Text>
            : <><Image source={MODELS.speaker[0]} style={{ width: 25 * Math.min(1, MODELS.speaker[1]), height: 25 / Math.max(1, MODELS.speaker[1]), opacity: sound && canSpeak ? 1 : 0.35 }} accessibilityIgnoresInvertColors />
              {!(sound && canSpeak) && <View pointerEvents="none" style={{ position: 'absolute', left: '50%', top: '50%', marginLeft: -17, marginTop: -1.5, width: 34, height: 3, borderRadius: 2, backgroundColor: c.soft, transform: [{ rotate: '-32deg' }] }} />}</>}
        </Pressable>
        {wide && last && !ended && <Button c={c} main title={finish} onPress={() => { markRead(); trip.learned(0); onFinish(); }} />}
      </View>
    </View>
  );
  const player = <Player c={c} wide={!!wide} playing={mode !== 'paused'} onPlay={() => setMode(mode === 'paused' ? 'tour' : 'paused')} sentence={sentence} idea={go} rate={rate} onRate={(next) => change({ rate: next })} pages={pages} at={at} listen={bar} onGo={goTo} first={at === 0} last={last} />;
  const low = wide ? wide.bottom : 0, foot = wide ? (shown ? 82 : 14) + low : 14, side = wide ? (shown ? 78 : 0) + wide.edge.left : 0;
  // the room for the scene, without the phone's own buttons, and what the controls leave of it
  const free = wide ? { left: wide.edge.left, right: wide.edge.right, top: 0, foot: (captions ? 56 : 6) + low } : { left: 0, right: 0, top: 0, foot: !captions ? 10 : small ? 130 : 100 };
  const left = wide && shown && !whole ? { left: side, right: wide.edge.right, top: 30, foot: (captions ? 122 : 84) + low } : free;
  return (
    <View style={{ flex: 1 }}>
      {!wide && <View key="head" style={{ paddingHorizontal: 12, paddingVertical: 6 }}>{head}</View>}
      <View key="scene" {...turn.current.panHandlers} style={{ flex: 1, overflow: 'hidden', backgroundColor: c.panel }}>
        {scenes ? <Stage words={concept.say} scenes={scenes} c={c} idea={at} listen={stage} label={concept.picture.note} free={free} now={left} /> : <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center', paddingLeft: free.left + (left.left > free.left ? 78 : 0), paddingRight: free.right, paddingTop: left.top, paddingBottom: left.foot + 34 }} accessible accessibilityRole="image" accessibilityLabel={concept.picture.note}>
          {/* a lesson that has no scenes yet shows its simple picture, as large as there is room for */}
          <View style={{ width: wide ? 420 : 264, alignItems: 'center', transform: [{ scale: wide ? 1.15 : 1.2 }] }}>
            <Picture {...concept.picture} clock={clock} c={c} />
            <Text style={{ color: c.soft, fontSize: 13, marginTop: 6 }}>{concept.picture.note}</Text>
          </View>
        </View>}
        {!!wide && <Pressable key="touch" accessibilityRole="button" onPress={() => (shown ? touch(0) : wake())} accessibilityLabel={shown ? 'Hide the controls' : 'Show the controls'} style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, cursor: 'default' }} />}
        <Caption key="words" concept={concept} greeting={greeting} c={c} small={small} easy={way.easy} listen={caption} whole={whole} wide={!!wide} foot={foot} side={side} right={wide ? wide.edge.right : 0} hidden={(offer || !captions) && !whole} again={() => sentence(0)} />
        {offer && !whole && (
          <View key="end" pointerEvents="box-none" style={{ position: 'absolute', left: side, right: free.right, top: wide ? 56 : 0, bottom: wide ? 82 + low : 0, alignItems: 'center', justifyContent: 'flex-end', padding: 10 }}>
            <View style={{ width: '100%', maxWidth: 520, borderRadius: 18, backgroundColor: c.page, borderWidth: 1.5, borderColor: c.line, paddingVertical: 10, paddingHorizontal: 12, gap: 8 }}>
              <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800', textAlign: 'center' }}>{hi('You have finished this lesson.')}</Text>
              <View style={{ flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'center', gap: 10 }}>
                <Button c={c} title="Start again" onPress={startAgain} />
                <Button c={c} main title={finish === 'Start' ? 'Watch it learn' : finish} onPress={() => { markRead(); trip.learned(0); onFinish(); }} />
              </View>
            </View>
          </View>
        )}
        {!!wide && (
          <View key="controls" pointerEvents={shown ? 'box-none' : 'none'} onStartShouldSetResponderCapture={() => { wake(); return false; }} onFocus={() => { if (!shown) wake(); }} style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, opacity: shown ? 1 : 0 }}>
            <View style={{ position: 'absolute', left: 0, top: 0, bottom: 0, flexDirection: 'row', paddingLeft: wide.edge.left, backgroundColor: c.page }}>{wide.rail}</View>
            <View pointerEvents="box-none" style={{ position: 'absolute', left: 88 + wide.edge.left, right: 10 + wide.edge.right, top: 8 }}>{head}</View>
            <View style={{ position: 'absolute', left: 88 + wide.edge.left, right: 10 + wide.edge.right, bottom: 8 + low, borderRadius: 18, backgroundColor: c.page, padding: 6 }}>{player}</View>
          </View>
        )}
      </View>
      {!wide && (
        <View key="player" style={{ gap: 8, paddingHorizontal: 16, paddingVertical: 8 }}>
          {player}
          {last && !ended && <Button c={c} main title={finish} onPress={() => { markRead(); trip.learned(0); onFinish(); }} />}
        </View>
      )}
    </View>
  );
}
