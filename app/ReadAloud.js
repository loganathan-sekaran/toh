// Reading aloud what is on the screen: a quiz question, or a step of a lab. One round speaker button
// with three states (see core/readAloud.js), and next to it a button for how fast he speaks.
// Whether things are read by themselves is one setting for all quizzes and labs, and the speed is the
// one of the lessons.
import { useContext, useEffect, useRef, useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { speedOf } from './classes';
import { Beat } from './Counters';
import { LOOK, plainly, pressed, stateOf } from './core/readAloud';
import { SPEEDS, nextSpeed } from './core/voices';
import { Icon, OnScreen } from './Mascot';
import { canSpeak, hush, say } from './narrator';
import { useStored } from './store';
import { useTouring } from './calm';
import { useSpot } from './spots';

// `text` gives what is to be read now. It is read by itself whenever one of `when` changes, after `wait`
// milliseconds, unless `quiet`. `hint` says for a screen reader what the button reads.
// `plain` is for a page that is read only when asked for: its button turns nothing off. `before` is called before a press reads.
// Gives `buttons`, to be drawn where they belong, and `speak` to say something else, such as a choice.
export function useReadAloud({ text, when, c, grade, quiet = false, wait = 0, hint, plain = false, before }) {
  const [settings, change] = useStored('settings'), here = useContext(OnScreen);
  // behind the tour nothing is read by itself: the tour speaks about the buttons instead
  const touring = useTouring(), spot = useSpot('read-aloud');
  const on = settings.readQuiz !== false, auto = canSpeak && settings.sound && on && !quiet && !plain && !touring;
  const [reading, setReading] = useState(false), turn = useRef(0), rate = speedOf(settings.rate, grade);
  const speak = (words, more = {}) => {
    hush();
    const mine = ++turn.current, over = () => { if (turn.current === mine) setReading(false); };
    setReading(true);
    say(words, { ...settings, ...more }, { onDone: over, onError: over });
  };
  const stop = () => { turn.current++; hush(); setReading(false); };
  const talking = useRef(false); talking.current = reading;
  const read = (more) => speak(text(), more);
  useEffect(() => {
    // read only when asked for: he still stops when the page changes or is left
    if (!auto || !here) return () => { if (talking.current) stop(); };
    const timer = setTimeout(read, wait);
    return () => { clearTimeout(timer); stop(); };
  }, [...when, here, auto]);
  // The one button: it reads, or stops him and turns read aloud off for what follows, or turns it on again.
  const state = plain ? plainly.state(reading) : stateOf({ on, reading }), look = plain ? { icon: LOOK[state].icon, label: plainly.label(state) } : LOOK[state];
  const press = () => { const does = plain ? plainly.press(state) : pressed(state); if (does.read && before) before(); if (does.stop) stop(); if (does.set !== undefined) change({ readQuiz: does.set }); if (does.read && !(does.set && settings.sound && !quiet)) read(); }; // turned on with the voice on, it begins by itself
  // Faster or slower: what he is reading begins again at the new speed.
  const faster = () => { const next = nextSpeed(rate); change({ rate: next }); if (reading) read({ rate: next }); };
  const round = { height: 48, borderRadius: 24, alignItems: 'center', justifyContent: 'center', borderWidth: 1.5 };
  const buttons = canSpeak ? (
    <View ref={spot} collapsable={false} style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
      <Pressable onPress={faster} accessibilityRole="button" accessibilityLabel={`Reading speed: ${SPEEDS[rate]}. Change it`} testID="read-speed"
        style={({ pressed: down }) => ({ ...round, minWidth: 48, paddingHorizontal: 8, backgroundColor: c.panel, borderColor: c.line, opacity: down ? 0.7 : 1 })}>
        <Text style={{ color: c.ink, fontSize: 14, fontWeight: '800' }}>{SPEEDS[rate]}</Text>
      </Pressable>
      <Pressable onPress={press} accessibilityRole="button" accessibilityLabel={look.label} accessibilityHint={hint} testID={`read-${state}`}
        style={({ pressed: down }) => ({ ...round, width: 48, backgroundColor: state === 'speaking' ? c.pop : c.panel, borderColor: state === 'off' ? c.line : c.accent, opacity: down ? 0.7 : 1 })}>
        <Beat on={state === 'speaking'}><Icon name={look.icon} size={26} /></Beat>
      </Pressable>
    </View>
  ) : null;
  return { buttons, speak, auto, wanted: canSpeak && settings.sound && on && here && !touring };
}

// The line at the top of a page of a lesson that says what can be read there, with its buttons. `children` stand in the
// place of the words. When `follow` changes, `next` is read by itself, if things are read aloud at all: the next part of a
// correction that was asked for.
export function ReadPage({ text, when = [], c, grade, before, follow = 0, next, children, style }) {
  const { buttons, speak, wanted } = useReadAloud({ text, when, c, grade, plain: true, before, hint: 'Reads the words on this page' }), was = useRef(follow);
  useEffect(() => { if (was.current === follow) return; was.current = follow; if (wanted && next) speak(next()); }, [follow]);
  if (!buttons && !children) return null;
  return (
    <View style={[{ flexDirection: 'row', alignItems: 'center', gap: 8, paddingHorizontal: 16, paddingTop: 8 }, style]}>
      <View style={{ flex: 1 }}>{children || <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Listen to this page</Text>}</View>
      {buttons}
    </View>
  );
}
// One of several things on a page, of which one is shown: the others are kept, and count as out of sight.
export function Side({ on, children }) {
  const here = useContext(OnScreen);
  return <OnScreen.Provider value={here && on}><View style={{ display: on ? 'flex' : 'none' }}>{children}</View></OnScreen.Provider>;
}
