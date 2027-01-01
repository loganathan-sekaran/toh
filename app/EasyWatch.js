// The Watch tab for the younger classes: what to look at, a few plain words on how it goes, and
// the speed. The lessons use it in place of their own texts and tables.
import { Text, View } from 'react-native';
import { Mascot } from './Mascot';
import { useName } from './useName';
import { watchFor } from './classes';
import { SPEEDS, SPEED_NAMES } from './useSim';
import { Slider, styles } from './ui';

export function EasyStatus({ lesson, pose, c }) {
  return (
    <View style={{ paddingHorizontal: 16, paddingTop: 6, flexDirection: 'row', alignItems: 'center', gap: 10 }}>
      <Mascot pose={pose} size={84} />
      <Text style={{ flex: 1, color: c.ink, fontSize: 16, lineHeight: 22, minHeight: 88 }}>{watchFor(lesson)}</Text>
    </View>
  );
}

// `state`: 'new', 'learning', 'paused', 'good' or 'bad'.
const WORDS = {
  new: ['Ready?', 'Press the big button and watch it learn.'],
  learning: ['It is learning!', 'It guesses, it makes mistakes, and it gets a little better every time.'],
  paused: ['A little break.', 'Press the big button to go on.'],
  good: ['It did it!', 'It was not easy, but it kept trying. Now try the quiz!'],
  bad: ['Not yet.', 'It still makes mistakes. Let it try some more.'],
};
export const easyWords = (state) => WORDS[state];
export function EasyWatch({ state, t, c }) {
  const { hi } = useName(), [plain, text] = WORDS[state], title = state === 'learning' ? plain : hi(plain);
  return (
    <View style={[styles.block, { paddingTop: 14 }]}>
      <Text accessibilityLiveRegion="polite" style={{ color: state === 'good' ? c.best : c.ink, fontSize: 24, lineHeight: 30, fontWeight: '800' }}>{title}</Text>
      <Text style={{ color: c.ink, fontSize: 18, lineHeight: 26, marginTop: 2 }}>{text}</Text>
      <View style={[styles.between, { marginTop: 18 }]}>
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Slow or fast?</Text>
        <Text style={{ color: c.ink, fontSize: 16 }}>{(t.names || SPEED_NAMES)[t.speed]}</Text>
      </View>
      <Slider c={c} label="Speed" text={(t.names || SPEED_NAMES)[t.speed]} value={t.speed} count={t.count || SPEEDS.length} onChange={t.setSpeed} />
    </View>
  );
}
