// The Settings screen: how the app looks, and who reads the lessons to you.
import { useEffect, useState } from 'react';
import { Platform, Pressable, ScrollView, Text, View } from 'react-native';
import { canSpeak, findVoices, hush, say } from './narrator';
import { Mascot } from './Mascot';
import { Prop } from './Prop';
import { clock } from './core/journey';
import { allowReminders, canRemind } from './reminders';
import { useStored } from './store';
import { useName } from './useName';
import { find } from './core/themes';
import { Swatches } from './Themes';
import { choiceName } from './classes';
import { Heading, Segments, Slider, styles } from './ui';

const sample = (called) => `Hello${called ? `, ${called}` : ''}. I am Professor Pico. Let us find out how a machine learns.`;

export function Settings({ c, width, bottom, onBack, openWelcome, openName, openThemes }) {
  const { called } = useName();
  const [learner] = useStored('learner'), [{ own }] = useStored('themes');
  const [settings, change] = useStored('settings');
  const look = find(settings.look, own);
  const [voices, setVoices] = useState(null); // null while looking
  useEffect(() => { let here = true; findVoices().then((list) => { if (here) setVoices(list); }); return () => { here = false; hush(); }; }, []);
  const [refused, setRefused] = useState(false);
  const remind = async (on) => {
    if (!on) { setRefused(false); change({ remind: false }); return; }
    const ok = await allowReminders();
    setRefused(!ok); change({ remind: ok });
  };
  const play = (next) => { hush(); say(sample(called), { ...settings, ...next }); };
  const all = [{ id: null, name: "The device's own choice", about: 'whatever your device normally uses' }, ...(voices || [])];
  const gone = settings.voice && voices && !voices.some((v) => v.id === settings.voice);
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
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{refused ? 'Your phone does not allow this app to show notifications. You can allow them in the settings of your phone, under Apps, AI Tutor.' : 'A short message on days when you have not learned yet. If you stay away for two weeks, it stops by itself.'}</Text>
            </View>
          </>
        )}

        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Movement</Heading>
        </View>
        <Segments options={{ on: 'Things move', off: 'All keep still' }} value={settings.calm ? 'off' : 'on'} onChange={(v) => change({ calm: v === 'off' })} c={c} />

        <View style={[styles.block, { marginTop: 10 }]}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Mascot pose="read" size={76} /><Heading c={c}>Professor Pico's voice</Heading></View>
          {!canSpeak && <Text style={[styles.body, { color: c.soft }]}>This browser cannot speak. The captions carry every word.</Text>}
        </View>
        {canSpeak && (
          <>
            <Segments options={{ on: 'Voice on', off: 'Voice off' }} value={settings.sound ? 'on' : 'off'} onChange={(v) => { hush(); change({ sound: v === 'on' }); }} c={c} />
            <Segments options={{ slower: 'Slower', normal: 'Normal', faster: 'Faster' }} value={settings.rate} onChange={(rate) => { change({ rate }); play({ rate }); }} c={c} />
            <View style={styles.block}>
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>
                {voices === null ? 'Looking for the voices on this device.'
                  : voices.length === 0 ? 'This device lists no English voices, so it will use its own choice.'
                    : `Tap a voice to choose it and hear it. ${voices.length === 1 ? 'There is 1 English voice' : `There are ${voices.length} English voices`} here.`}
                {gone ? ' The voice you chose before is no longer on this device.' : ''}
                {Platform.OS === 'android' ? " To add more, open Android's settings and search for text-to-speech." : ''}
              </Text>
              <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 12 }}>
                {all.map((v) => {
                  const on = gone ? v.id === null : settings.voice === v.id;
                  return (
                    <Pressable key={v.id || 'device'} onPress={() => { change({ voice: v.id }); play({ voice: v.id }); }} role="radio" aria-checked={on}
                      style={{ borderRadius: 12, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: on ? c.panel : 'transparent', paddingHorizontal: 12, paddingVertical: 10 }}>
                      <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{v.name}{on ? '  ✓' : ''}</Text>
                      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{v.about}</Text>
                    </Pressable>
                  );
                })}
              </View>
            </View>
          </>
        )}
      </ScrollView>
    </View>
  );
}
