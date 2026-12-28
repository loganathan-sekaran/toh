// The tour at the start: a few pages over the home screen that say what is in the app and where its
// controls are (see core/tour.js). It stays until it is read to its end or skipped, and it can be
// taken again from Settings.
import { useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { Icon, Mascot } from './Mascot';
import { STEPS, after } from './core/tour';
import { Button } from './ui';

export function Tour({ c, width, top = 0, bottom = 0, onDone }) {
  const [at, setAt] = useState(0), step = STEPS[at], last = at === STEPS.length - 1;
  // the pictures of a page stand in one row, as large as the screen lets them
  const gap = 12, count = step.icons ? step.icons.length : 1, tile = Math.min(84, Math.floor((Math.min(width - 40, 460) - gap * (count - 1)) / count));
  const go = (by) => { const to = after(at, by); if (to === null) onDone(); else setAt(to); };
  return (
    <View accessibilityViewIsModal aria-modal style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, paddingTop: top, paddingBottom: bottom + 12, backgroundColor: c.page }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', height: 48, paddingHorizontal: 16 }}>
        <Text style={{ color: c.soft, fontSize: 15, fontWeight: '700' }}>Tour: {at + 1} of {STEPS.length}</Text>
        {!last && <Pressable onPress={onDone} accessibilityRole="button" accessibilityLabel="Skip the tour" style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, justifyContent: 'center', backgroundColor: c.panel }}>
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Skip the tour</Text>
        </Pressable>}
      </View>
      <ScrollView style={{ flex: 1 }} contentContainerStyle={{ flexGrow: 1, alignItems: 'center', justifyContent: 'center', padding: 20 }}>
        <View accessible accessibilityRole="header" accessibilityLabel={`${step.title}. ${step.text}`} style={{ width: Math.min(width - 40, 460), alignItems: 'center' }}>
          <View testID="tour-pictures" style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap, minHeight: 130, marginBottom: 14 }}>
            {step.pico ? <Mascot key={step.key} pose={step.pico} size={130} />
              : step.icons.map((name) => <View key={name} style={{ width: tile, height: tile, borderRadius: tile * 0.28, alignItems: 'center', justifyContent: 'center', backgroundColor: c.panel }}><Icon name={name} size={Math.round(tile * 0.66)} /></View>)}
          </View>
          <Text style={{ color: c.ink, fontSize: 26, lineHeight: 32, fontWeight: '800', textAlign: 'center' }}>{step.title}</Text>
          <Text style={{ color: c.ink, fontSize: 17, lineHeight: 25, textAlign: 'center', marginTop: 10 }}>{step.text}</Text>
        </View>
      </ScrollView>
      <View style={{ flexDirection: 'row', justifyContent: 'center', gap: 6, marginBottom: 12 }}>
        {STEPS.map((s, i) => <View key={s.key} style={{ width: i === at ? 18 : 8, height: 8, borderRadius: 4, backgroundColor: i === at ? c.accent : c.line }} />)}
      </View>
      <View style={{ flexDirection: 'row', gap: 10, width: Math.min(width - 32, 460), alignSelf: 'center' }}>
        {at > 0 && <Button c={c} grow title="‹ Back" onPress={() => go(-1)} />}
        <Button c={c} main grow title={last ? 'Start learning' : 'Next ›'} onPress={() => go(1)} />
      </View>
    </View>
  );
}
