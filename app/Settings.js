// The Settings screen: how the app looks, and who reads the lessons to you.
import { useEffect, useState } from 'react';
import { Platform, Pressable, ScrollView, Text, View } from 'react-native';
import { canSpeak, findVoices, hush, say } from './narrator';
import { Mascot } from './Mascot';
import { useStored } from './store';
import { Heading, Segments, styles } from './ui';

const SAMPLE = 'Hello. I am your tutor. Let us find out how a machine learns.';

export function Settings({ c, width, bottom, onBack }) {
  const [settings, change] = useStored('settings');
  const [voices, setVoices] = useState(null); // null while looking
  useEffect(() => { let here = true; findVoices().then((list) => { if (here) setVoices(list); }); return () => { here = false; hush(); }; }, []);
  const play = (next) => { hush(); say(SAMPLE, { ...settings, ...next }); };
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
          <Heading c={c}>Theme</Heading>
        </View>
        <Segments options={{ auto: 'Automatic', light: 'Light', dark: 'Dark' }} value={settings.theme} onChange={(theme) => change({ theme })} c={c} />
        <View style={[styles.block, { marginTop: 10 }]}>
          <Heading c={c}>Movement</Heading>
        </View>
        <Segments options={{ on: 'The Professor moves', off: 'He keeps still' }} value={settings.calm ? 'off' : 'on'} onChange={(v) => change({ calm: v === 'off' })} c={c} />

        <View style={[styles.block, { marginTop: 10 }]}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Mascot pose="read" size={76} /><Heading c={c}>The tutor's voice</Heading></View>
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
