// Everybody who learns on this device. Tap a profile to use it. The one in use can get another
// name or picture, and any but the last can be deleted.
import { useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { Avatar, AvatarChoice } from './Avatar';
import { choiceName } from './classes';
import { calledOf } from './core/names';
import { rank, streak, total } from './core/journey';
import { sound } from './sounds';
import { addProfile, everybody, removeProfile, switchProfile, useStored } from './store';
import { Button, Heading } from './ui';

export function Profiles({ c, width, bottom, onBack, openName }) {
  const [profiles] = useStored('profiles'), [learner, change] = useStored('learner'), [picking, setPicking] = useState(false), [sure, setSure] = useState(null);
  const all = everybody(), many = all.length > 1;
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text></Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Profiles</Text>
      </View>
      <ScrollView contentContainerStyle={{ paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 6 }}>{many ? 'Who is learning now? Everybody has their own progress, points and settings.' : 'Add a profile for someone else, and each of you keeps your own progress, points and settings.'}</Text>
        {all.map((p) => {
          const on = p.id === profiles.active, points = total(p.journey.points), days = streak(p.journey.days, new Date()), name = calledOf(p.learner) || 'No name yet';
          return (
            <View key={p.id} style={{ borderRadius: 18, borderWidth: 3, borderColor: on ? c.accent : c.panel, backgroundColor: c.panel, marginTop: 12, overflow: 'hidden' }}>
              <Pressable onPress={() => { if (!on) { sound('open'); switchProfile(p.id); } }} role="radio" aria-checked={on} aria-label={`${name}${on ? ', in use' : ''}`} style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 14, padding: 12, opacity: pressed && !on ? 0.7 : 1 })}>
                <Avatar learner={p.learner} size={62} />
                <View style={{ flex: 1 }}>
                  <Text style={{ color: c.ink, fontSize: 19, lineHeight: 24, fontWeight: '800' }}>{name}</Text>
                  <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{p.learner.level ? `${choiceName(p.learner)}\n` : ''}{rank(points).name}, {points.toLocaleString()} points{days > 0 ? `, ${days} day streak` : ''}</Text>
                </View>
                <Text style={{ color: c.accent, fontSize: 15, fontWeight: '800' }}>{on ? '✓ In use' : 'Use ›'}</Text>
              </Pressable>
              {on && (
                <View style={{ flexDirection: 'row', gap: 8, paddingHorizontal: 12, paddingBottom: 12 }}>
                  {[[picking ? 'Close' : 'Picture', () => setPicking(!picking)], ['Name', openName]].map(([title, press]) => <Pressable key={title} onPress={press} accessibilityRole="button" accessibilityLabel={title === 'Close' ? 'Close the pictures' : `Change the ${title.toLowerCase()}`} style={{ minHeight: 44, borderRadius: 22, paddingHorizontal: 16, justifyContent: 'center', backgroundColor: c.page }}><Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>{title}</Text></Pressable>)}
                </View>
              )}
              {on && picking && <View style={{ paddingHorizontal: 12, paddingBottom: 14 }}><AvatarChoice learner={learner} c={{ ...c, panel: c.page }} onChange={(photo) => change({ photo })} /></View>}
              {many && (
                <Pressable onPress={() => { if (sure === p.id) removeProfile(p.id); else setSure(p.id); }} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', paddingHorizontal: 14, borderTopWidth: 1, borderColor: c.line }}>
                  <Text style={{ color: sure === p.id ? c.circles : c.soft, fontSize: 14, fontWeight: '700' }}>{sure === p.id ? `Tap again to delete ${name} with all progress and points, for good` : 'Delete this profile'}</Text>
                </Pressable>
              )}
            </View>
          );
        })}
        <View style={{ marginTop: 16 }}><Button c={c} main title="Add a profile" onPress={() => { sound('open'); addProfile(); }} /></View>
        <View style={{ marginTop: 20 }}><Heading c={c}>Good to know</Heading></View>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The app opens with the profile that was used last. Profiles stay on this device, unless you make a backup, and have no password, so anybody using it can open each of them.</Text>
      </ScrollView>
    </View>
  );
}
