// Where the average blame comes from: the share of every example, what they add up to, and the division. It stands under the
// training at the moment when the average is used. The numbers are the real ones, see core/shares.js and core/line.js.
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { kindOf, written } from './core/shares';
import { short, whole } from './lessons/neuron-words';

const Card = ({ title, children, c }) => (
  <View style={{ borderRadius: 16, borderWidth: 2, borderColor: c.accent, padding: 12, marginBottom: 16 }}>
    <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{title}</Text>
    {children}
  </View>
);
const Say = ({ children, c }) => <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, marginTop: 4 }}>{children}</Text>;
const Row = ({ name, sum, strong, c }) => (
  <View accessible style={{ marginTop: 8 }}>
    <Text style={{ color: c.soft, fontSize: 14, lineHeight: 18 }}>{name}</Text>
    <Text style={{ color: strong ? c.accent : c.ink, fontSize: 17, lineHeight: 23, fontWeight: '800' }}>{sum}</Text>
  </View>
);
const More = ({ open, onPress, all, c }) => <Pressable onPress={onPress} accessibilityRole="button" accessibilityState={{ expanded: open }} style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '800' }}>{open ? 'Show fewer' : all}</Text></Pressable>;

// One neuron: every house with its error and its size. The one that was followed comes first.
const FEW = 4;
export function Houses({ r, c }) {
  const [open, setOpen] = useState(false), list = [r.houses.find((h) => h.k === r.at), ...r.houses.filter((h) => h.k !== r.at)], shown = open ? list : list.slice(0, FEW), left = list.length - shown.length;
  const cell = (text, wide, more) => <Text numberOfLines={1} style={{ flex: wide, color: c.ink, fontSize: 14, lineHeight: 20, textAlign: 'right', ...more }}>{text}</Text>, head = { color: c.soft, fontWeight: '700' };
  return (
    <Card title="Where the average comes from" c={c}>
      <Say c={c}>{`What was done for house ${r.at + 1} is done for ${r.n < r.all ? `the ${r.n} houses of this batch` : `each of the ${r.n} houses`}. The blame of the weight is error × size. The blame of the base is the error itself.`}</Say>
      <View style={{ flexDirection: 'row', gap: 6, marginTop: 8 }}>{cell('House', 1.1, { ...head, textAlign: 'left' })}{cell('Error', 1, head)}{cell('Size', 1, head)}{cell('Error × size', 1.5, head)}</View>
      {shown.map((h) => (
        <View key={h.k} accessible accessibilityLabel={`House ${h.k + 1}: error ${short(h.off)}, times size ${short(h.size)}, is ${short(h.blame)}`} style={{ flexDirection: 'row', gap: 6, paddingVertical: 2, borderRadius: 6, backgroundColor: h.k === r.at ? c.panel : 'transparent' }}>
          {cell(String(h.k + 1), 1.1, { textAlign: 'left', fontWeight: '700' })}{cell(short(h.off), 1)}{cell(short(h.size), 1)}{cell(short(h.blame), 1.5, { fontWeight: '800' })}
        </View>
      ))}
      {list.length > FEW && <More c={c} open={open} onPress={() => setOpen(!open)} all={`... and ${left} more. Show all ${list.length}`} />}
      <Row c={c} name={`Error × size of all ${r.n} houses, added up`} sum={whole(r.total.w)} />
      <Row c={c} strong name="Divided by the number of houses: the average for the weight" sum={`${whole(r.total.w)} ÷ ${r.n} = ${short(r.slope.w)}`} />
      <Row c={c} strong name="The same with the errors alone: the average for the base" sum={`${whole(r.total.b)} ÷ ${r.n} = ${short(r.slope.b)}`} />
    </Card>
  );
}

// The networks: the shares of all examples in one of their weights, and how far it moves.
const SOME = 12, SAYS = {
  adam: 'Adam compares the average with the averages before it, and makes a step of it',
  pace: 'Divided by the size that it usually has, it becomes the step',
};
export function Shares({ told, lesson, c }) {
  const [open, setOpen] = useState(false), { one, many, way } = kindOf(lesson), { parts, total, average } = written(told), shown = open ? parts : parts.slice(0, SOME), n = parts.length;
  const places = Math.max(3, Math.ceil(-Math.log10(told.rate)) + 1), write = (v) => v.toFixed(places), step = way === 'plain' ? average : ((told.before - told.after) / told.rate).toFixed(2), signed = Number(step) < 0 ? `(${step})` : step;
  return (
    <Card title="Where the average comes from" c={c}>
      <Say c={c}>{`We look at one weight. Each of the ${n} ${many} gives it a share of the blame. A share of 0 comes from a ${one} that did not use this weight.`}</Say>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 5, marginTop: 8 }}>
        {shown.map((v, i) => <View key={i} style={{ borderRadius: 8, backgroundColor: c.panel, paddingHorizontal: 7, paddingVertical: 3 }}><Text style={{ color: c.ink, fontSize: 14, lineHeight: 19, fontWeight: '700' }}>{v}</Text></View>)}
      </View>
      {n > SOME && <More c={c} open={open} onPress={() => setOpen(!open)} all={`... and ${n - SOME} more. Show all ${n}`} />}
      <Row c={c} name={`All ${n} shares added up`} sum={total} />
      <Row c={c} strong name={told.by === n ? `Divided by the number of ${many}: the average, or gradient` : `Divided by the ${told.by} neighbours of these words: the average, or gradient`} sum={`${total} ÷ ${told.by} = ${average}`} />
      {way !== 'plain' && <Row c={c} name={SAYS[way]} sum={`${average} → ${step}`} />}
      <Row c={c} strong name={`The new weight: old weight - learning rate × ${way === 'plain' ? 'average' : 'step'}`} sum={`${write(told.before)} - ${told.rate} × ${signed} = ${write(told.after)}`} />
    </Card>
  );
}
