// The tour (see core/tour.js). It asks first whether it is wanted, and whether with the voice. Then it
// goes through a few pages on what is in the app, shows the controls one after the other, each lit up
// where it stands on the screen, and ends with a last page. Every stop is read aloud like a lesson,
// unless the tour is muted, which is possible at every stop. Nothing goes on by itself.
import { useEffect, useRef, useState } from 'react';
import { Animated, Easing, Platform, Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { setGuiding, setTourTab, setTouring, useBusy } from './calm';
import { Icon, Mascot, useMayMove } from './Mascot';
import { Rise } from './Motion';
import { speedOf } from './classes';
import { followAll } from './core/pace';
import { ASK, STOPS, after, captionPlace, markedAt, sceneOf, spoken } from './core/tour';
import { RATES, stopsOf } from './core/voices';
import { canSpeak, hush, say } from './narrator';
import { measure, moveFor, nudge, seenIn, useSpot } from './spots';
import { Stage } from './Stage';
import { scenesFor } from './scenes';
import { peek, useStored } from './store';
import { Button } from './ui';

const NATIVE = Platform.OS !== 'web', DIM = 'rgba(6, 12, 24, 0.72)', PAD = 6, NO_EDGES = { left: 0, right: 0, top: 0, foot: 0 };

// The light around a control: everything else is dimmed, and a ring breathes around it.
function Spotlight({ rect, c, wide }) {
  const may = useMayMove(), v = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    if (!may || !rect) { v.setValue(0); return undefined; }
    const loop = Animated.loop(Animated.sequence([
      Animated.timing(v, { toValue: 1, duration: 700, easing: Easing.inOut(Easing.quad), useNativeDriver: NATIVE }),
      Animated.timing(v, { toValue: 0, duration: 700, easing: Easing.inOut(Easing.quad), useNativeDriver: NATIVE }),
    ]));
    loop.start();
    return () => loop.stop();
  }, [may, !!rect]);
  if (!rect) return <View testID="tour-dim" style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: DIM }} />;
  // the ring stays on the screen, also around something that is as wide as the screen
  const x = Math.max(4, rect.x - PAD), y = Math.max(4, rect.y - PAD), w = Math.min(rect.width + 2 * PAD, wide - 4 - x), h = rect.height + 2 * PAD;
  return (
    <>
      <View style={{ position: 'absolute', left: 0, right: 0, top: 0, height: y, backgroundColor: DIM }} />
      <View style={{ position: 'absolute', left: 0, right: 0, top: y + h, bottom: 0, backgroundColor: DIM }} />
      <View style={{ position: 'absolute', left: 0, width: x, top: y, height: h, backgroundColor: DIM }} />
      <View style={{ position: 'absolute', left: x + w, right: 0, top: y, height: h, backgroundColor: DIM }} />
      <Animated.View testID="tour-ring" pointerEvents="none" style={{ position: 'absolute', left: x - 2, top: y - 2, width: w + 4, height: h + 4, borderRadius: 16, borderWidth: 4, borderColor: c.pop, transform: [{ scale: v.interpolate({ inputRange: [0, 1], outputRange: [1, 1.06] }) }] }} />
    </>
  );
}

// `openLesson` opens the lesson whose controls are shown, and `closeLesson` goes back to the home screen.
export function Tour({ c, width, top = 0, bottom = 0, onDone, openLesson, closeLesson }) {
  const [settings] = useStored('settings'), { width: across, height } = useWindowDimensions();
  const [at, setAt] = useState(null), stop = at === null ? null : STOPS[at], last = at === STOPS.length - 1; // null: it has not been started yet
  const [cardTall, setCardTall] = useState(250); // how tall the card of words about a control is, once it is drawn
  const [quiet, setQuiet] = useState(!settings.sound || !canSpeak), [rect, setRect] = useState(null), own = useSpot('tour');
  useBusy(true); // no celebration comes over the tour
  // The screen that the stop needs is brought behind it: the home screen, or a lesson that does not read.
  const scene = sceneOf(stop);
  const part = (stop && stop.tab) || 'ideas';
  useEffect(() => { setTourTab(part); return () => setTourTab('ideas'); }, [part]);
  useEffect(() => {
    if (scene !== 'lesson') return undefined;
    setTouring(true); openLesson();
    return () => { setTouring(false); closeLesson(); };
  }, [scene]);
  // The home screen shows its first page from the top while its controls are shown.
  const home = !!stop && stop.kind === 'spot' && stop.where === 'home';
  useEffect(() => { setGuiding(home); return () => setGuiding(false); }, [home]);
  // Where the control of this stop stands, measured against the tour itself. A control that scrolls with
  // its page is first brought into view, and only what can be seen of it is lit. It is asked for more
  // than once, because a screen that has just opened is still moving into its place.
  const [frame, setFrame] = useState(null);
  useEffect(() => {
    setRect(null);
    if (!stop || stop.kind !== 'spot') return undefined;
    let on = true;
    const look = async () => {
      const own = await measure('tour'), view = stop.inside ? await measure(stop.inside) : null;
      let spot = await measure(stop.spot);
      const move = moveFor(spot, view);
      if (move !== 0 && on) { nudge(stop.where, move); await new Promise((done) => setTimeout(done, 90)); spot = await measure(stop.spot); }
      const seen = seenIn(spot, view);
      if (!on) return;
      setFrame(own);
      setRect(seen ? { ...seen, x: seen.x - (own ? own.x : 0), y: seen.y - (own ? own.y : 0) } : null);
    };
    const waits = [350, 800, 1400].map((ms) => setTimeout(look, ms));
    return () => { on = false; waits.forEach(clearTimeout); };
  }, [at, across, height]);
  // Each stop is gone through sentence by sentence as in a lesson: aloud, or in silence when the tour is
  // muted, each sentence then getting the time it would take to say, for its scene. Where he is in the text is
  // followed (see core/pace.js), so that the sentence and the word can be marked and the scene of a page
  // moves in step with the words.
  const [place, setPlace] = useState(null), stage = useRef(null);
  useEffect(() => {
    setPlace(null);
    if (!stop) return undefined;
    const text = spoken(stop), offset = text.length - stop.text.length, rate = speedOf(settings.rate, peek('learner').grade), letter = 75 * RATES.normal / (RATES[rate] || RATES.normal);
    const reading = followAll({ text, from: 0, stops: stopsOf(text, text), letter, voice: quiet ? 'silent' : `${settings.voice}|${rate}` });
    let over = false, shown = '', turns = null;
    // muted, the scenes still move on, but nothing is marked in the text: there is no voice to follow
    const show = (index) => { setPlace(quiet ? null : index); if (stage.current) stage.current(index === null ? stop.text.length : Math.max(0, index - offset)); };
    const look = () => {
      const spot = over ? null : reading.at(Date.now()), now = spot && `${spot.index}`;
      if (spot && now !== shown) { shown = now; show(spot.index); }
    };
    // when he has said it all, the marks go, and the scene keeps its last picture
    const end = () => { over = true; show(null); };
    const ticker = setInterval(look, 120);
    const wait = setTimeout(() => {
      if (quiet) {
        let k = 0;
        const turn = () => { if (k >= reading.says.length) { end(); return; } reading.start(k, Date.now()); look(); const time = letter * (reading.says[k].length + 1); k++; turns = setTimeout(turn, time); };
        turn();
        return;
      }
      say(reading.says, settings, {
        onStart: (k) => { if (!over) { reading.start(k, Date.now()); look(); } },
        onDone: (k) => { if (!over) { reading.done(k, Date.now()); if (k === reading.says.length - 1) end(); } },
        onBoundary: (k, e) => { if (!over && e && Number.isFinite(e.charIndex)) { reading.call(k, e.charIndex, Date.now()); look(); } },
      });
    }, 250);
    return () => { over = true; clearTimeout(wait); clearTimeout(turns); clearInterval(ticker); reading.stop(Date.now()); if (!quiet) hush(); };
  }, [at, quiet]);
  // The scenes of a page, one for each of its sentences, where it has them.
  const scenes = stop && stop.kind !== 'spot' ? scenesFor(stop.text) : null;
  // The words of the stop, with the sentence being read shaded and the word being said marked.
  const marked = stop ? markedAt(stop, place) : null;
  const words = marked && marked.pieces.map((piece, k) => <Text key={k} testID={piece.mark ? `tour-${piece.mark}` : undefined} style={piece.mark === 'word' ? { backgroundColor: c.pop, color: c.onPop } : piece.mark === 'sentence' ? { backgroundColor: c.line } : null}>{piece.text}</Text>);
  const titleLook = marked && marked.title ? { backgroundColor: c.line } : null;
  const leave = () => { hush(); onDone(); };
  const go = (by) => { const to = after(at, by); if (to === null) leave(); else setAt(to); };
  const full = { position: 'absolute', top: 0, left: 0, right: 0, bottom: 0 };
  const skip = (
    <Pressable onPress={leave} accessibilityRole="button" accessibilityLabel="Skip the tour" style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, alignItems: 'center', justifyContent: 'center', backgroundColor: c.panel }}>
      <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Skip the tour</Text>
    </Pressable>
  );

  // ---- The question at the start.
  if (!stop) {
    return (
      <View accessibilityViewIsModal aria-modal style={[full, { paddingTop: top, paddingBottom: bottom + 12, backgroundColor: c.page, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 20 }]}>
        <View style={{ width: Math.min(width - 40, 460), alignItems: 'center' }}>
          <Mascot pose="wave" size={150} />
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 26, lineHeight: 32, fontWeight: '800', textAlign: 'center', marginTop: 8 }}>{ASK.title}</Text>
          <Text style={{ color: c.ink, fontSize: 17, lineHeight: 25, textAlign: 'center', marginTop: 10, marginBottom: 18 }}>{ASK.text}</Text>
          <View style={{ alignSelf: 'stretch', gap: 10 }}>
            <Button c={c} main title="Start the tour" onPress={() => { setQuiet(!canSpeak); setAt(0); }} />
            <Button c={c} title="Start it muted" onPress={() => { setQuiet(true); setAt(0); }} />
            {skip}
          </View>
        </View>
      </View>
    );
  }
  const voice = (
    <Pressable onPress={() => setQuiet(!quiet)} disabled={!canSpeak} accessibilityRole="switch" accessibilityState={{ checked: quiet }} aria-checked={quiet} accessibilityLabel={quiet ? 'The tour is muted. Read it aloud' : 'Mute the tour'}
      style={{ minHeight: 44, minWidth: 44, paddingHorizontal: 12, borderRadius: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 6, backgroundColor: quiet ? c.pop : c.panel }}>
      <Icon name={quiet ? 'mute' : 'voice'} size={22} />
      {stop.kind !== 'spot' && <Text style={{ color: quiet ? c.onPop : c.ink, fontSize: 15, fontWeight: '700' }}>{quiet ? 'Muted' : 'Mute'}</Text>}
    </Pressable>
  );
  const count = <Text style={{ color: c.soft, fontSize: 15, fontWeight: '700' }}>Tour: {at + 1} of {STOPS.length}</Text>;
  const buttons = (
    <View style={{ flexDirection: 'row', gap: 10 }}>
      {at > 0 && <Button c={c} grow title="‹ Back" onPress={() => go(-1)} />}
      <Button c={c} main grow title={last ? 'Start learning' : 'Next ›'} onPress={() => go(1)} />
    </View>
  );

  // ---- A control, lit up where it stands. The real screen is behind it, and cannot be touched meanwhile.
  if (stop.kind === 'spot') {
    // the card of words is put where it does not hide the control, and never off the screen
    const tall = frame ? frame.height : height, wide = frame ? frame.width : across, card = { width: Math.min(wide - 24, 420), height: cardTall }, where = captionPlace(rect, wide, tall, card), side = where.side;
    return (
      <View ref={own} collapsable={false} accessibilityViewIsModal aria-modal style={full}>
        <Spotlight rect={rect} c={c} wide={frame ? frame.width : across} />
        <View testID={`tour-caption-${side}`} onLayout={(e) => { const h = Math.round(e.nativeEvent.layout.height); if (h > 0 && Math.abs(h - cardTall) > 2) setCardTall(h); }} style={{ position: 'absolute', left: where.left, top: where.top, width: card.width }}>
          <View style={{ borderRadius: 20, backgroundColor: c.page, padding: 14, gap: 8 }}>
            <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>{count}<View style={{ flexDirection: 'row', gap: 6 }}>{voice}{skip}</View></View>
            {/* Professor Pico says it himself, as in a lesson */}
            <View style={{ flexDirection: 'row', alignItems: 'flex-start', gap: 8 }}>
              <Mascot pose="point" size={60} />
              <View accessible accessibilityRole="header" accessibilityLabel={spoken(stop)} style={{ flex: 1 }}>
                <Text style={{ color: c.ink, fontSize: 20, lineHeight: 26, fontWeight: '800' }}><Text testID={titleLook ? 'tour-title-read' : undefined} style={titleLook}>{stop.title}</Text></Text>
                <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 4 }}>{words}</Text>
              </View>
            </View>
            {buttons}
          </View>
        </View>
      </View>
    );
  }

  // ---- A page on what is in the app, and the last page.
  const beside = !!scenes || !stop.pico; // he stands beside his words, unless he is the picture of the page himself
  const gap = 12, n = stop.icons ? stop.icons.length : 1, tile = Math.min(84, Math.floor((Math.min(width - 40, 460) - gap * (n - 1)) / n));
  return (
    <View accessibilityViewIsModal aria-modal style={[full, { paddingTop: top, paddingBottom: bottom + 12, backgroundColor: c.page }]}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8, height: 48, paddingHorizontal: 16 }}>
        {count}
        <View style={{ flexDirection: 'row', gap: 6 }}>{voice}{!last && skip}</View>
      </View>
      <ScrollView style={{ flex: 1 }} contentContainerStyle={{ flexGrow: 1, alignItems: 'center', justifyContent: 'center', padding: 20 }}>
        <View accessible accessibilityRole="header" accessibilityLabel={spoken(stop)} style={{ width: Math.min(width - 40, 460), alignItems: 'center' }}>
          {/* a scene for the sentence he is saying, as in a lesson */}
          {!!scenes && (
            <View testID="tour-scene" style={{ alignSelf: 'stretch', height: Math.round(Math.min(width - 40, 460) * 0.56), borderRadius: 20, overflow: 'hidden', backgroundColor: c.board, marginBottom: 14 }}>
              <Stage words={stop.text} scenes={scenes} c={c} idea={at} listen={stage} label={stop.title} free={NO_EDGES} />
            </View>
          )}
          {!scenes && <View testID="tour-pictures" style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap, minHeight: 130, marginBottom: 14 }}>
            {stop.pico ? <Mascot key={stop.key} pose={stop.pico} size={130} />
              // the pictures of a page come in one after the other, as the scenes of a lesson do
              : stop.icons.map((name, k) => <Rise key={`${stop.key} ${name}`} delay={160 * k} from={26}><View style={{ width: tile, height: tile, borderRadius: tile * 0.28, alignItems: 'center', justifyContent: 'center', backgroundColor: c.panel }}><Icon name={name} size={Math.round(tile * 0.66)} /></View></Rise>)}
          </View>}
          <Text style={{ color: c.ink, fontSize: 26, lineHeight: 32, fontWeight: '800', textAlign: 'center' }}><Text testID={titleLook ? 'tour-title-read' : undefined} style={titleLook}>{stop.title}</Text></Text>
          {/* his words stand in his speech bubble, and on a page of pictures he stands beside it */}
          <View style={{ flexDirection: 'row', alignItems: 'flex-end', gap: 6, marginTop: 12 }}>
            {beside && <Mascot pose={stop.pico || 'point'} size={72} />}
            <View testID="tour-bubble" style={{ flex: 1, borderRadius: 18, borderBottomLeftRadius: beside ? 4 : 18, backgroundColor: c.panel, padding: 14 }}>
              <Text style={{ color: c.ink, fontSize: 17, lineHeight: 25, textAlign: beside ? 'left' : 'center' }}>{words}</Text>
            </View>
          </View>
        </View>
      </ScrollView>
      <View style={{ flexDirection: 'row', justifyContent: 'center', gap: 4, marginBottom: 12 }}>
        {STOPS.map((s, i) => <View key={i} style={{ width: i === at ? 16 : 6, height: 6, borderRadius: 3, backgroundColor: i === at ? c.accent : c.line }} />)}
      </View>
      <View style={{ width: Math.min(width - 32, 460), alignSelf: 'center' }}>{buttons}</View>
    </View>
  );
}
