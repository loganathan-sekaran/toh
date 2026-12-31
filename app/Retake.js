// The notice over a question, a card or pairs that were missed and come back in the same run (see core/retake.js).
import { Text, View } from 'react-native';

export function Retake({ words, c }) {
  return (
    <View testID="retake" accessible accessibilityLiveRegion="polite" accessibilityLabel={`${words.title} ${words.note}`} style={{ flexDirection: 'row', alignItems: 'center', gap: 10, borderRadius: 14, backgroundColor: c.pop, paddingHorizontal: 12, paddingVertical: 10, marginTop: 4, marginBottom: 10 }}>
      <Text style={{ color: c.onPop, fontSize: 24, lineHeight: 28, fontWeight: '800' }}>↻</Text>
      <View style={{ flex: 1 }}>
        <Text style={{ color: c.onPop, fontSize: 16, lineHeight: 22, fontWeight: '800' }}>{words.title}</Text>
        <Text style={{ color: c.onPop, fontSize: 14, lineHeight: 19 }}>{words.note}</Text>
      </View>
    </View>
  );
}
