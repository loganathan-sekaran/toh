// The daily mix: one short quiz from all lessons practised so far, led by what was missed.
import { Pressable, Text, View } from 'react-native';
import { Practice } from './Practice';

export function DailyMix({ c, width, bottom, onBack }) {
  return (
    <View style={{ flex: 1, width, alignSelf: 'center', paddingBottom: bottom }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text></Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Fine-tuning</Text>
      </View>
      <Practice lesson="mix" c={c} toIdeas={onBack} />
    </View>
  );
}
