// One press makes everything quiet for a while: Professor Pico's voice, the music and the sounds. The
// next press brings back what was set before (see core/mute.js). It is on the home screen and at the
// top of the Settings screen, so that it is never far.
import { Pressable, Text } from 'react-native';
import { Icon } from './Mascot';
import { isMuted, toggled } from './core/mute';
import { hush } from './narrator';
import { useStored } from './store';

export function MuteButton({ c, wordy = false }) {
  const [settings, change] = useStored('settings'), quiet = isMuted(settings);
  return (
    <Pressable onPress={() => { if (!quiet) hush(); change(toggled(settings)); }} accessibilityRole="switch" accessibilityState={{ checked: quiet }} aria-checked={quiet}
      accessibilityLabel={quiet ? 'Everything is muted. Turn the sound back on' : 'Mute everything'}
      style={{ minHeight: 44, minWidth: 44, paddingHorizontal: wordy ? 12 : 0, borderRadius: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 6, backgroundColor: quiet ? c.pop : c.panel }}>
      <Icon name={quiet ? 'mute' : 'voice'} size={24} />
      {wordy && <Text style={{ color: quiet ? c.onPop : c.ink, fontSize: 15, fontWeight: '700' }}>{quiet ? 'Muted' : 'Mute'}</Text>}
    </Pressable>
  );
}
