// Professor Pico's voice: on or off, how fast, and which of the voices on this device. Used in
// the settings and in the welcome, where only the first few are shown until you ask for all.
import { useEffect, useState } from 'react';
import { Platform, Pressable, Text, View } from 'react-native';
import { speedOf } from './classes';
import { SPEEDS } from './core/voices';
import { findVoices, hush, say } from './narrator';
import { useStored } from './store';
import { Segments, styles } from './ui';
import { useName } from './useName';

export function VoiceChoice({ c, few = Infinity }) {
  const [settings, change] = useStored('settings'), [learner] = useStored('learner'), { called } = useName(), [more, setMore] = useState(false);
  const [voices, setVoices] = useState(null); // null while looking
  useEffect(() => { let here = true; findVoices().then((list) => { if (here) setVoices(list); }); return () => { here = false; hush(); }; }, []);
  const play = (next) => { hush(); say(`Hello${called ? `, ${called}` : ''}. I am Professor Pico. Let us find out how a machine learns.`, { ...settings, ...next }); };
  const all = [{ id: null, name: "The device's own choice", about: 'whatever your device normally uses' }, ...(voices || [])];
  const gone = settings.voice && voices && !voices.some((v) => v.id === settings.voice);
  // the few are one of each kind of English, and the one in use is always among them
  const kind = (v) => v.name.replace(/ \d+$/, ''), firsts = all.filter((v, i) => all.findIndex((w) => kind(w) === kind(v)) === i).slice(0, few);
  const shown = more || all.length <= few + 1 ? all : all.filter((v) => firsts.includes(v) || v.id === settings.voice);
  return (
    <>
      <Segments options={{ on: 'Voice on', off: 'Voice off' }} value={settings.sound ? 'on' : 'off'} onChange={(v) => { hush(); change(v === 'on' ? { sound: true } : { sound: false, captions: true }); if (v === 'on') play({}); }} c={c} />
      <View style={{ paddingHorizontal: 16, marginTop: 14 }}>
        <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{settings.sound ? 'How fast I speak' : 'How fast the lessons go'}</Text>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{settings.sound ? 'The scenes move along with my voice, so they go at this speed too.' : 'The words and the scenes go at this speed.'}</Text>
      </View>
      <Segments options={SPEEDS} value={speedOf(settings.rate, learner.grade)} onChange={(rate) => { change({ rate }); if (settings.sound) play({ rate }); }} c={c} />
      {settings.sound && <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800', paddingHorizontal: 16, marginTop: 16, marginBottom: -14 }}>Which voice</Text>}
      {settings.sound && (
        <View style={styles.block}>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>
            {voices === null ? 'Looking for the voices on this device.'
              : voices.length === 0 ? 'This device lists no English voices, so it will use its own choice.'
                : `Tap a voice to choose it and hear it. ${voices.length === 1 ? 'There is 1 English voice' : `There are ${voices.length} English voices`} here.`}
            {gone ? ' The voice you chose before is no longer on this device.' : ''}
            {Platform.OS === 'android' ? " To add more, open Android's settings and search for text-to-speech." : ''}
          </Text>
          <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 12 }}>
            {shown.map((v) => {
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
          {shown.length < all.length && <Pressable onPress={() => setMore(true)} accessibilityRole="button" style={{ minHeight: 46, justifyContent: 'center', alignItems: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>Show all {all.length} voices</Text></Pressable>}
        </View>
      )}
    </>
  );
}
