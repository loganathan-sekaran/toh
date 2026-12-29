// What is said when a quiz or a lab was all right in its very first run: how often that was so far, and
// how many of them in a row (see core/journey.js).
import { Text, View } from 'react-native';
import { Icon } from './Mascot';

export const FirstTry = ({ feat, c }) => (
  <View accessible style={{ flexDirection: 'row', alignItems: 'center', gap: 10, alignSelf: 'stretch', borderRadius: 16, borderWidth: 2, borderColor: c.best, backgroundColor: c.panel, paddingHorizontal: 12, paddingVertical: 8, marginTop: 10 }}>
    <Icon name="target" size={44} />
    <View style={{ flex: 1 }}>
      <Text style={{ color: c.best, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>All right at the very first try!</Text>
      <Text style={{ color: c.ink, fontSize: 14, lineHeight: 19 }}>{feat.count === 1 ? 'That is your first one.' : `That is ${feat.count} so far${feat.row > 1 ? `, and ${feat.row} in a row` : ''}.`}</Text>
    </View>
  </View>
);
