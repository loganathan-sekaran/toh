// The round picture of a profile: a photo, one of the ready-made ones, or the first letter of the name.
import { useState } from 'react';
import { Image, Pressable, Text, View } from 'react-native';
import { MODELS } from './models';
import { pickPhoto } from './photo';

const PICS = ['cat', 'dog', 'horse', 'goat', 'cat_black', 'dog_white', 'sun', 'tree', 'gold_star', 'crown', 'car', 'bus', 'boat', 'strawberry', 'apple', 'globe', 'gamepad', 'iris_big'];
const TINTS = ['#ffd9a8', '#c9ecdf', '#d8d2fb', '#ffd0dd', '#cfe4fb', '#f3e6a8'], INK = '#24356b';
const tint = (text) => TINTS[[...text].reduce((n, ch) => (n * 31 + ch.codePointAt(0)) % 9973, 7) % TINTS.length];

export function Avatar({ learner, size }) {
  const { photo, name } = learner, round = { width: size, height: size, borderRadius: size / 2, overflow: 'hidden', alignItems: 'center', justifyContent: 'center' };
  if (photo && photo.photo) return <View accessible={false} style={round}><Image source={{ uri: photo.photo }} style={{ width: size, height: size }} fadeDuration={0} accessibilityIgnoresInvertColors /></View>;
  if (photo && MODELS[photo.pic]) return <View accessible={false} style={[round, { backgroundColor: tint(photo.pic) }]}><Image source={MODELS[photo.pic][0]} style={{ width: size * 0.76, height: size * 0.76 }} resizeMode="contain" fadeDuration={0} accessibilityIgnoresInvertColors /></View>;
  return <View accessible={false} style={[round, { backgroundColor: tint(name || '') }]}><Text style={{ color: INK, fontSize: size * 0.46, lineHeight: size * 0.6, fontWeight: '800' }}>{name ? [...name][0].toUpperCase() : '☺'}</Text></View>;
}

// Choosing one. `onChange` takes { photo }, { pic } or null for the letter.
export function AvatarChoice({ learner, onChange, c }) {
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState(false), now = learner.photo;
  const fromDevice = async () => {
    setBusy(true); setFailed(false);
    const photo = await pickPhoto();
    setBusy(false);
    if (photo === 'failed') setFailed(true); else if (photo) onChange({ photo });
  };
  const chip = { minHeight: 46, borderRadius: 23, paddingHorizontal: 16, justifyContent: 'center', backgroundColor: c.panel };
  return (
    <View style={{ gap: 10 }}>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
        <Pressable onPress={fromDevice} disabled={busy} accessibilityRole="button" style={[chip, { backgroundColor: c.accent, opacity: busy ? 0.6 : 1 }]}><Text style={{ color: c.onAccent, fontSize: 15, fontWeight: '700' }}>{busy ? 'One moment' : 'A photo from this device'}</Text></Pressable>
        {!!now && <Pressable onPress={() => onChange(null)} accessibilityRole="button" style={chip}><Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>No picture</Text></Pressable>}
      </View>
      {failed && <Text accessibilityLiveRegion="polite" style={{ color: c.circles, fontSize: 14, lineHeight: 19 }}>This picture could not be used. Please try another one.</Text>}
      <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
        {PICS.map((pic) => {
          const on = !!now && now.pic === pic;
          return <Pressable key={pic} onPress={() => onChange({ pic })} role="radio" aria-checked={on} aria-label={pic.replace('_', ' ')} style={{ borderRadius: 30, borderWidth: 3, borderColor: on ? c.accent : 'transparent', padding: 1 }}><Avatar learner={{ photo: { pic }, name: '' }} size={48} /></Pressable>;
        })}
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>A photo stays on this device, unless you make a backup.</Text>
    </View>
  );
}
