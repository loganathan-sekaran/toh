// The Settings screen, in groups: who you are, your goals, how the app looks, the captions, Pico's voice, and the sounds.
import { useRef, useState } from 'react';
import { PanResponder, Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { canSpeak } from './narrator';
import { CaptionLook } from './CaptionLook';
import { canTurn } from './useTurn';
import { VoiceChoice } from './VoiceChoice';
import { Mascot } from './Mascot';
import { Prop } from './Prop';
import { clock } from './core/journey';
import { allowReminders, canRemind } from './reminders';
import { sound } from './sounds';
import { useStored } from './store';
import { Avatar } from './Avatar';
import { useName } from './useName';
import { find } from './core/themes';
import { Swatches } from './Themes';
import { isEasy, choiceName } from './classes';
import { Heading, Segments, Slider, styles } from './ui';

// The groups of settings, side by side. One is shown at a time: the tabs at the top choose it, and so
// does a swipe to the left or right. Each is short enough for most phones to show it whole.
const GROUPS = [['you', 'You'], ['goals', 'Goals'], ['look', 'Look'], ['captions', 'Captions'], ['colours', 'Colours'], ['voice', 'Voice'], ['sounds', 'Sounds']];

export function Settings({ c, width, bottom, onBack, openWelcome, openName, openThemes, openProfiles }) {
  const many = useStored('profiles')[0].list.length > 1;
  const { called } = useName();
  const [learner] = useStored('learner'), [{ own }] = useStored('themes');
  const [settings, change] = useStored('settings');
  const look = find(settings.look, own);
  const [refused, setRefused] = useState(false);
  const remind = async (on) => {
    if (!on) { setRefused(false); change({ remind: false }); return; }
    const ok = await allowReminders();
    setRefused(!ok); change({ remind: ok });
  };
  const [group, setGroup] = useState('you'), tabs = useRef(null), at = GROUPS.findIndex(([key]) => key === group);
  const go = (to) => { const next = Math.max(0, Math.min(GROUPS.length - 1, to)); if (next !== at) { sound('tab'); setGroup(GROUPS[next][0]); if (tabs.current) tabs.current.scrollTo({ x: Math.max(0, next * 92 - 80), animated: true }); } };
  // A swipe to the side goes to the next group. A slider or a row of colours that is being moved keeps the touch.
  const latest = useRef(null); latest.current = (by) => go(at + by);
  const swipe = useRef(PanResponder.create({
    onMoveShouldSetPanResponder: (e, g) => Math.abs(g.dx) > 28 && Math.abs(g.dx) > 2.4 * Math.abs(g.dy),
    onPanResponderRelease: (e, g) => { if (Math.abs(g.dx) > 60) latest.current(g.dx < 0 ? 1 : -1); },
  })).current;
  const { width: across, height: tall } = useWindowDimensions(), two = across > tall && across >= 640;
  // One section of a group. On its side, a phone shows two of them next to each other.
  const Part = ({ children }) => <View style={{ width: two ? '50%' : '100%', paddingBottom: 6 }}>{children}</View>;
  const pages = {
    you: (
      <>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>{many ? 'Profiles' : 'Sharing this app?'}</Heading>
          <Pressable onPress={openProfiles} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12, paddingVertical: 8, marginTop: 6 }}>
            <Avatar learner={learner} size={44} />
            <View style={{ flex: 1 }}><Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{many ? 'Switch or change profiles' : 'Add a profile'}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Everybody has their own progress, points and settings. A picture is possible too.</Text></View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Your name</Heading>
          <Pressable onPress={openName} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', minHeight: 52, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, marginTop: 6 }}>
            <Text style={{ flex: 1, color: called ? c.ink : c.soft, fontSize: 17, fontWeight: '800' }}>{called || 'Not given'}</Text><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>{called ? 'Change ›' : 'Add ›'}</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Your level</Heading>
          <Pressable onPress={openWelcome} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 10, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12, marginTop: 6 }}>
            <Mascot pose="note" size={56} />
            <View style={{ flex: 1 }}>
              <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{choiceName(learner)}</Text>
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{learner.test ? `Test: ${learner.test.right} of ${learner.test.of} right. ` : ''}Change it, or take the test again</Text>
            </View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </Part>
      </>
    ),
    goals: (
      <>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Daily goal</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Points a day. Each right answer brings 10.</Text>
        </View>
        <Segments options={{ 30: 'Easy: 30', 50: 'Usual: 50', 100: 'Keen: 100' }} value={String(settings.goal)} onChange={(v) => change({ goal: Number(v) })} c={c} />

        </Part>
        <Part>
        <View style={styles.block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}><Prop name="bell" size={40} /><Heading c={c}>Daily reminder</Heading></View>
          {!canRemind && <Text style={[styles.body, { color: c.soft }]}>A web page cannot remind you while it is closed. The app on your phone can.</Text>}
        </View>
        {canRemind && (
          <>
            <Segments options={{ on: 'Remind me', off: 'No reminder' }} value={settings.remind ? 'on' : 'off'} onChange={(v) => remind(v === 'on')} c={c} />
            <View style={styles.block}>
              {settings.remind && (
                <>
                  <View style={styles.between}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Time</Text><Text style={{ color: c.ink, fontSize: 16 }}>{clock(settings.remindAt)}</Text></View>
                  <Slider c={c} label="Time of the reminder" text={clock(settings.remindAt)} count={35} value={(settings.remindAt - 360) / 30} onChange={(k) => change({ remindAt: 360 + 30 * k })} />
                </>
              )}
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{refused ? 'Your phone does not allow this app to show notifications. You can allow them in the settings of your phone, under Apps, Easy Learn AI.' : 'A short message on days when you have not learned yet. If you stay away for two weeks, it stops by itself.'}</Text>
            </View>
          </>
        )}
        </Part>
      </>
    ),
    look: (
      <>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Theme</Heading>
        </View>
        <Segments options={{ auto: 'System', light: 'Light', dark: 'Dark' }} value={settings.theme} onChange={(theme) => change({ theme })} c={c} />
        <View style={{ paddingHorizontal: 16, marginTop: 8 }}>
          <Pressable onPress={openThemes} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12 }}>
            <Swatches theme={look} />
            <View style={{ flex: 1 }}><Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{look.name}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Choose another theme, or make your own</Text></View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Movement</Heading>
        </View>
        <Segments options={{ on: 'Things move', off: 'All keep still' }} value={settings.calm ? 'off' : 'on'} onChange={(v) => change({ calm: v === 'off' })} c={c} />

        </Part>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Portrait or landscape</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{canTurn ? 'For the whole app. In landscape the scenes of a lesson fill the screen.' : 'On this page the app follows the shape of the window. Turn your phone on its side to see the scenes fill the screen.'}</Text>
        </View>
        {canTurn && <Segments options={{ tall: 'Portrait', wide: 'Landscape', auto: 'As I hold it' }} value={settings.screen || 'tall'} onChange={(screen) => change({ screen })} c={c} />}

        </Part>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Screen</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Keep it on while the app is open, so that it does not go dark in the middle of a lesson. This uses more battery.</Text>
        </View>
        <Segments options={{ on: 'Stay on', off: 'Let it sleep' }} value={settings.awake ? 'on' : 'off'} onChange={(v) => change({ awake: v === 'on' })} c={c} />
        </Part>
      </>
    ),
    captions: (
      <>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Captions</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The words Pico is saying, over the scene of a lesson. The CC button in a lesson does the same, and what you choose stays for all lessons.</Text>
        </View>
        <Segments options={{ on: 'Captions on', off: 'Captions off' }} value={settings.captions ? 'on' : 'off'} onChange={(v) => change({ captions: v === 'on' })} c={c} />
        </Part>
        {settings.captions && <Part><CaptionLook c={c} part="box" /></Part>}
      </>
    ),
    colours: (
      <>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Caption colours</Heading>
          {!settings.captions && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The captions are off. Turn them on under Captions to see these.</Text>}
        </View>
        </Part>
        {settings.captions && <Part><CaptionLook c={c} part="marks" /></Part>}
      </>
    ),
    voice: (
      <>
        <Part>
        <View style={styles.block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Mascot pose="read" size={56} /><Heading c={c}>Professor Pico's voice</Heading></View>
          {!canSpeak && <Text style={[styles.body, { color: c.soft }]}>This browser cannot speak. The captions carry every word.</Text>}
        </View>
        {canSpeak && <VoiceChoice c={c} few={4} />}
        </Part>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Quiz questions</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{canSpeak ? 'Pico can read each question and its answers to you. The speaker button next to a question reads it at any time, as often as you like.' : 'This browser cannot speak.'}</Text>
        </View>
        {canSpeak && <Segments options={{ on: 'Read them aloud', off: 'Only when I tap' }} value={(settings.readQuiz === null || settings.readQuiz === undefined ? isEasy(learner.grade) : settings.readQuiz) ? 'on' : 'off'} onChange={(v) => change(v === 'on' ? { readQuiz: true, sound: true } : { readQuiz: false })} c={c} />}
        </Part>
      </>
    ),
    sounds: (
      <>
        <Part>
        <View style={styles.block}>
          <Heading c={c}>Music and sounds</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>For screens, answers and rewards. They are softer while Pico speaks. His voice has its own group, Voice.</Text>
        </View>
        <Segments options={{ off: 'Off', soft: 'Soft', full: 'Louder' }} value={settings.effects} onChange={(effects) => { change({ effects }); setTimeout(() => sound('right'), 150); }} c={c} />
        </Part>
      </>
    ),
  };
  return (
    <View style={{ flex: 1, width: two ? Math.min(across, 980) : width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: two ? 40 : 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
          <Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text>
        </Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Settings</Text>
      </View>
      <View>
        <ScrollView ref={tabs} horizontal showsHorizontalScrollIndicator={false} accessibilityRole="tablist" contentContainerStyle={{ paddingHorizontal: 12, gap: 6, paddingBottom: 8 }}>
          {GROUPS.map(([key, name], i) => (
            <Pressable key={key} onPress={() => go(i)} role="tab" aria-selected={key === group} accessibilityLabel={`${name} settings`}
              style={{ minHeight: 44, minWidth: 64, paddingHorizontal: 16, borderRadius: 22, alignItems: 'center', justifyContent: 'center', backgroundColor: key === group ? c.accent : c.panel }}>
              <Text style={{ color: key === group ? c.onAccent : c.ink, fontSize: 15, fontWeight: '800' }}>{name}</Text>
            </Pressable>
          ))}
        </ScrollView>
      </View>
      <View {...swipe.panHandlers} style={{ flex: 1, borderTopWidth: 1, borderColor: c.line }}>
        <ScrollView key={group} contentContainerStyle={{ paddingTop: 4, paddingBottom: 12, flexDirection: 'row', flexWrap: 'wrap' }}>
          {pages[group]}
        </ScrollView>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 12, paddingTop: 6, paddingBottom: bottom + 8, borderTopWidth: 1, borderColor: c.line }}>
          <Pressable onPress={() => go(at - 1)} disabled={at === 0} accessibilityRole="button" accessibilityLabel="The group before" style={{ minHeight: 44, minWidth: 96, justifyContent: 'center', opacity: at === 0 ? 0 : 1 }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>{at > 0 ? `‹ ${GROUPS[at - 1][1]}` : ''}</Text></Pressable>
          <View style={{ flexDirection: 'row', gap: 6 }}>{GROUPS.map(([key]) => <View key={key} style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: key === group ? c.accent : c.line }} />)}</View>
          <Pressable onPress={() => go(at + 1)} disabled={at === GROUPS.length - 1} accessibilityRole="button" accessibilityLabel="The next group" style={{ minHeight: 44, minWidth: 96, justifyContent: 'center', alignItems: 'flex-end', opacity: at === GROUPS.length - 1 ? 0 : 1 }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>{at < GROUPS.length - 1 ? `${GROUPS[at + 1][1]} ›` : ''}</Text></Pressable>
        </View>
      </View>
    </View>
  );
}
