// The four certificates, with the learner's name. What each needs is in core/certificates.js.
// Celebrate.js notes the day on which one was earned.
import { Pressable, ScrollView, Text, View } from 'react-native';
import { Mascot } from './Mascot';
import { Medal } from './Medal';
import { Bar } from './Motion';
import { standing } from './core/certificates';
import { certifiable } from './path';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { useName } from './useName';
import { useWay } from './useWay';
import { Button, Heading } from './ui';

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const longDay = (day) => { const [y, m, d] = day.split('-').map(Number); return `${d} ${MONTHS[m - 1]} ${y}`; };

// All of them, with how far each is, and the day for those that were earned.
export const certificateKey = (id, way) => (['none', 'depth'].includes(way.grade) ? id : `${id}@${way.grade}`);
export function useCertificates() {
  const { journey } = useJourney(), way = useWay(), [progress] = useStored('progress');
  return standing(certifiable(way)[0], progress, certifiable(way)[1]).map((x) => ({ ...x, day: journey.certified[certificateKey(x.id, way)] }));
}

export function Certificates({ c, show }) {
  const list = useCertificates(), way = useWay();
  return (
    <>
      <Heading c={c}>Certificates</Heading>
      <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Pass the quizzes of the lessons, and each certificate appears with your name on it.</Text>
      {list.map((x) => {
        const how = x.day ? longDay(x.day) : x.perfect ? (way.grade === 'none' ? 'Choose "I want to learn in depth" in the settings, then get every quiz fully right' : `Every quiz fully right: ${x.done} of ${x.need}`) : `${x.done} of ${x.need} lessons passed`;
        return (
          <Pressable key={x.id} onPress={() => show(x.id)} disabled={!x.day} accessibilityRole="button" accessibilityLabel={`${x.name} certificate. ${how}`} style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 68, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12, paddingVertical: 9, marginTop: 8 }}>
            <Medal id={x.medal} size={46} earned={!!x.day} />
            <View style={{ flex: 1 }}>
              <Text style={{ color: x.day ? c.ink : c.soft, fontSize: 16, fontWeight: '800' }}>{x.name}</Text>
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{how}</Text>
              {!x.day && x.done > 0 && <View style={{ marginTop: 5 }}><Bar value={x.done / x.need} c={c} height={6} back={c.line} /></View>}
            </View>
            {!!x.day && <Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>Open ›</Text>}
          </Pressable>
        );
      })}
    </>
  );
}

const NIGHT = '#24356b';
export function Certificate({ id, c, width, bottom, onBack, openName }) {
  const x = useCertificates().find((it) => it.id === id), { called } = useName(), way = useWay();
  // Large, but small enough for its longest word.
  const size = Math.floor(Math.min(32, (Math.min(width, 520) - 32 - 14 - 32) / (0.64 * Math.max(1, ...called.split(' ').map((w) => w.length)))));
  if (!x || !x.day) return null;
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to your progress" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Progress</Text></Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>Certificate</Text>
      </View>
      <ScrollView contentContainerStyle={{ padding: 16, paddingBottom: bottom + 24 }}>
        <View style={{ backgroundColor: '#fffaf0', borderRadius: 18, borderWidth: 5, borderColor: '#ffc93c', padding: 5, maxWidth: 520, width: '100%', alignSelf: 'center' }}>
          <View style={{ borderRadius: 11, borderWidth: 2, borderColor: NIGHT, paddingHorizontal: 16, paddingVertical: 20, alignItems: 'center' }}>
            <Medal id={x.medal} size={92} />
            <Text style={{ color: '#5b3fd6', fontSize: 28, lineHeight: 34, fontWeight: '800', textAlign: 'center', marginTop: 6 }}>{x.name}</Text>
            <Text style={{ color: '#5b3fd6', fontSize: 18, lineHeight: 24, fontWeight: '700' }}>Certificate</Text>
            <Text style={{ color: '#51666a', fontSize: 16, marginTop: 8 }}>This is awarded to</Text>
            <Text style={{ color: NIGHT, fontSize: size, lineHeight: Math.round(size * 1.25), fontWeight: '800', textAlign: 'center', marginTop: 4 }}>{called || 'a curious learner'}</Text>
            <View style={{ height: 2, alignSelf: 'stretch', marginHorizontal: 20, backgroundColor: '#ffc93c', marginVertical: 8 }} />
            <Text style={{ color: '#51666a', fontSize: 16, lineHeight: 23, textAlign: 'center' }}>{x.perfect ? `for answering the quizzes of all ${x.need} lessons without a mistake` : x.need === 1 ? 'for finishing the first lesson and its quiz' : `for finishing ${x.need} lessons and their quizzes`} in Easy Learn AI{x.perfect && way.grade === 'depth' ? ', at the level in depth' : ''}</Text>
            <View style={{ flexDirection: 'row', alignItems: 'flex-end', justifyContent: 'space-between', alignSelf: 'stretch', marginTop: 18 }}>
              <View><Text style={{ color: NIGHT, fontSize: 15, fontWeight: '700' }}>{longDay(x.day)}</Text><Text style={{ color: '#51666a', fontSize: 13 }}>Date</Text></View>
              <View style={{ alignItems: 'center' }}><Mascot pose="cap" size={84} /><Text style={{ color: NIGHT, fontSize: 15, fontWeight: '700' }}>Professor Pico</Text></View>
            </View>
          </View>
        </View>
        {!called && <View style={{ marginTop: 14, flexDirection: 'row' }}><Button c={c} main grow title="Put my name on it" onPress={openName} /></View>}
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 12, textAlign: 'center' }}>Take a screenshot to keep it or to show it to someone.</Text>
      </ScrollView>
    </View>
  );
}
