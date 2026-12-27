// The Settings screen: how the app looks, and who reads the lessons to you.
import { useEffect, useState } from 'react';
import { Platform, Pressable, ScrollView, Text, View } from 'react-native';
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
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
          <Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text>
        </Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Settings</Text>
      </View>
      <ScrollView contentContainerStyle={{ paddingBottom: bottom + 24 }}>
        <View style={styles.block}>
          <Heading c={c}>{many ? 'Profiles' : 'Sharing this app?'}</Heading>
          <Pressable onPress={openProfiles} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12, paddingVertical: 8, marginTop: 6 }}>
            <Avatar learner={learner} size={44} />
            <View style={{ flex: 1 }}><Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{many ? 'Switch or change profiles' : 'Add a profile'}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Everybody has their own progress, points and settings. A picture is possible too.</Text></View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Your name</Heading>
          <Pressable onPress={openName} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', minHeight: 52, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, marginTop: 6 }}>
            <Text style={{ flex: 1, color: called ? c.ink : c.soft, fontSize: 17, fontWeight: '800' }}>{called || 'Not given'}</Text><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>{called ? 'Change ›' : 'Add ›'}</Text>
          </Pressable>
        </View>
        <View style={[styles.block, { marginTop: 10 }]}>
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
        <View style={[styles.block, { marginTop: 10 }]}>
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
        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Daily goal</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Points a day. Each right answer brings 10.</Text>
        </View>
        <Segments options={{ 30: 'Easy: 30', 50: 'Usual: 50', 100: 'Keen: 100' }} value={String(settings.goal)} onChange={(v) => change({ goal: Number(v) })} c={c} />

        <View style={[styles.block, { marginTop: 10 }]}>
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

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Music and sounds</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>For screens, answers and rewards. They are softer while Pico speaks. His voice has a setting of its own below.</Text>
        </View>
        <Segments options={{ off: 'Off', soft: 'Soft', full: 'Louder' }} value={settings.effects} onChange={(effects) => { change({ effects }); setTimeout(() => sound('right'), 150); }} c={c} />

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Movement</Heading>
        </View>
        <Segments options={{ on: 'Things move', off: 'All keep still' }} value={settings.calm ? 'off' : 'on'} onChange={(v) => change({ calm: v === 'off' })} c={c} />

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Quiz questions</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{canSpeak ? 'Pico can read each question and its answers to you. The speaker button next to a question reads it at any time, as often as you like.' : 'This browser cannot speak.'}</Text>
        </View>
        {canSpeak && <Segments options={{ on: 'Read them aloud', off: 'Only when I tap' }} value={(settings.readQuiz === null || settings.readQuiz === undefined ? isEasy(learner.grade) : settings.readQuiz) ? 'on' : 'off'} onChange={(v) => change(v === 'on' ? { readQuiz: true, sound: true } : { readQuiz: false })} c={c} />}

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Captions</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The words Pico is saying, over the scene of a lesson. The CC button in a lesson does the same, and what you choose stays for all lessons.</Text>
        </View>
        <Segments options={{ on: 'Captions on', off: 'Captions off' }} value={settings.captions ? 'on' : 'off'} onChange={(v) => change({ captions: v === 'on' })} c={c} />
        {settings.captions && <CaptionLook c={c} />}

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Portrait or landscape</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{canTurn ? 'For the whole app. In landscape the scenes of a lesson fill the screen.' : 'On this page the app follows the shape of the window. Turn your phone on its side to see the scenes fill the screen.'}</Text>
        </View>
        {canTurn && <Segments options={{ tall: 'Portrait', wide: 'Landscape', auto: 'As I hold it' }} value={settings.screen || 'tall'} onChange={(screen) => change({ screen })} c={c} />}

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Screen</Heading>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Keep it on while the app is open, so that it does not go dark in the middle of a lesson. This uses more battery.</Text>
        </View>
        <Segments options={{ on: 'Stay on', off: 'Let it sleep' }} value={settings.awake ? 'on' : 'off'} onChange={(v) => change({ awake: v === 'on' })} c={c} />

        <View style={[styles.block, { marginTop: 10 }]}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Mascot pose="read" size={76} /><Heading c={c}>Professor Pico's voice</Heading></View>
          {!canSpeak && <Text style={[styles.body, { color: c.soft }]}>This browser cannot speak. The captions carry every word.</Text>}
        </View>
        {canSpeak && <VoiceChoice c={c} />}
      </ScrollView>
    </View>
  );
}
