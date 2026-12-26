// The home screen: a path of levels, each with its lessons.
import { Image, Pressable, ScrollView, Text, View } from 'react-native';
import { Icon, Mascot } from './Mascot';
import { LESSONS, LEVELS, passed } from './path';
import { useStored } from './store';

// Rendered in Blender by scripts/make_pictures.py.
const RENDERS = {
  basics: require('./assets/lessons/basics.png'),
  networks: require('./assets/lessons/networks.png'),
  line: require('./assets/lessons/line.png'),
  boundary: require('./assets/lessons/boundary.png'),
  flowers: require('./assets/lessons/flowers.png'),
  clusters: require('./assets/lessons/clusters.png'),
  digits: require('./assets/lessons/digits.png'),
  squeeze: require('./assets/lessons/squeeze.png'),
  letters: require('./assets/lessons/letters.png'),
  meanings: require('./assets/lessons/meanings.png'),
  mood: require('./assets/lessons/mood.png'),
  attention: require('./assets/lessons/attention.png'),
  maze: require('./assets/lessons/maze.png'),
  gan: require('./assets/lessons/gan.png'),
  tokens: require('./assets/lessons/tokens.png'),
  nextword: require('./assets/lessons/nextword.png'),
  rag: require('./assets/lessons/rag.png'),
  agent: require('./assets/lessons/agent.png'),
  lab: require('./assets/lessons/lab.png'),
  river: require('./assets/lessons/river.png'),
  hanoi: require('./assets/lessons/hanoi.png'),
};

const LAB = { key: 'lab', name: 'The Lab: make your own', kind: 'Your turn', about: 'Draw, type or build your own examples, and be led to a working model in seven steps.' };

function Card({ lesson, best, going, next, open, c }) {
  const done = passed(best);
  const state = done ? '✓ Done' : best ? `Best quiz: ${best.right} of ${best.of}` : going ? 'In progress' : next ? 'Up next' : null;
  return (
    <Pressable onPress={() => open(lesson.key)} accessibilityRole="button" accessibilityLabel={`${lesson.name}. ${lesson.kind}. ${lesson.about}${state ? ` ${state.replace('✓ ', '')}.` : ''}`}
      style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 14, marginTop: 12, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, borderWidth: 2, borderColor: next ? c.accent : c.panel, opacity: pressed ? 0.8 : 1 })}>
      <View style={{ width: 108, alignSelf: 'stretch', minHeight: 108, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
        <Image source={RENDERS[lesson.key]} style={{ width: 98, height: 98 }} resizeMode="contain" accessibilityIgnoresInvertColors />
      </View>
      <View style={{ flex: 1, paddingVertical: 10, paddingRight: 12 }}>
        <Text style={{ color: done ? c.best : next ? c.accent : c.soft, fontSize: 13, fontWeight: '700' }}>{state || lesson.kind}</Text>
        <Text style={{ color: c.ink, fontSize: 19, lineHeight: 24, fontWeight: '800' }}>{lesson.name}</Text>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20, marginTop: 2 }}>{lesson.about}</Text>
      </View>
    </Pressable>
  );
}

export function Home({ c, width, bottom, open, started, openSettings }) {
  const [progress] = useStored('progress');
  const order = LESSONS, next = order.find((l) => !passed(progress[l.key]));
  const done = order.filter((l) => passed(progress[l.key])).length;
  return (
    <ScrollView contentContainerStyle={{ width, alignSelf: 'center', paddingHorizontal: 16, paddingBottom: bottom + 24 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: 20 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
          <Mascot pose="point" size={76} />
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 34, lineHeight: 38, fontWeight: '800' }}>AI Tutor</Text>
        </View>
        <Pressable onPress={openSettings} accessibilityRole="button" style={{ minHeight: 44, paddingHorizontal: 14, borderRadius: 22, flexDirection: 'row', alignItems: 'center', gap: 7, backgroundColor: c.panel }}>
          <Icon name="settings" size={22} />
          <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Settings</Text>
        </Pressable>
      </View>
      <Text style={{ color: c.soft, fontSize: 16, lineHeight: 23, marginTop: 6 }}>
        Learn how AI learns. Small models train on this device while you watch every step. Follow the path, or open any lesson you like.
      </Text>
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, marginTop: 10 }}>
        <View style={{ flex: 1, height: 10, borderRadius: 5, backgroundColor: c.panel }}><View style={{ height: 10, borderRadius: 5, backgroundColor: c.best, width: `${100 * done / order.length}%` }} /></View>
        <Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{done} of {order.length} done</Text>
      </View>
      <Card lesson={LAB} open={open} c={c} />
      {LEVELS.map((level, i) => {
        const lessons = order.filter((l) => l.level === i);
        if (lessons.length === 0) return null;
        return (
          <View key={level.name} style={{ marginTop: 24 }}>
            <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>{level.name}</Text>
            <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{level.about}</Text>
            {lessons.map((lesson) => <Card key={lesson.key} lesson={lesson} best={progress[lesson.key]} going={started.includes(lesson.key)} next={lesson === next} open={open} c={c} />)}
          </View>
        );
      })}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 14 }}>A lesson is done when you get at least 5 of 6 right in its quiz.</Text>
    </ScrollView>
  );
}
