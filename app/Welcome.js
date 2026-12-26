// The welcome. Professor Pico asks for the class, how much the learner knows, and a few
// questions, and writes the answers on his pad. Together they choose the first lesson.
// It can be opened again from the settings.
import { useEffect, useMemo, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { CLASSES, NONE, TEST, isEasy, isSmall, keyFor, nameOf, number, placement, spoken, startAt, testLessons } from './classes';
import { hush, say } from './narrator';
import { Mascot } from './Mascot';
import { Rise } from './Motion';
import { Prop } from './Prop';
import { Question } from './Practice';
import { buildTest } from './practice';
import { wayFor } from './path';
import { useStored } from './store';
import { LIGHT } from './ui';

const VIOLET = '#3a2596', YELLOW = '#ffc93c', NIGHT = '#1d1160';
const FACES = ['😶', '🙂', '🙂', '🙂', '😀', '😀', '😀', '😎', '😎', '🤓', '🤓'];

function Big({ title, onPress, quiet }) {
  return (
    <Pressable onPress={onPress} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 54, borderRadius: 27, paddingHorizontal: 22, alignItems: 'center', justifyContent: 'center', marginTop: 12, backgroundColor: quiet ? '#ffffff22' : YELLOW, transform: [{ scale: pressed ? 0.97 : 1 }] })}>
      <Text style={{ color: quiet ? '#ffffff' : NIGHT, fontSize: 17, lineHeight: 22, fontWeight: '800', textAlign: 'center' }}>{title}</Text>
    </Pressable>
  );
}

// What he has written down so far, as a sheet from his pad.
function Notes({ lines }) {
  if (lines.length === 0) return null;
  return (
    <View style={{ backgroundColor: '#fffaf0', borderRadius: 10, borderTopWidth: 8, borderColor: '#e0457b', paddingHorizontal: 14, paddingVertical: 8, transform: [{ rotate: '-2deg' }] }}>
      {lines.map((line) => <Rise key={line} when from={10}><Text style={{ color: '#24356b', fontSize: 16, lineHeight: 25, fontWeight: '700', borderBottomWidth: 1, borderColor: '#c9d3da' }}>✓ {line}</Text></Rise>)}
    </View>
  );
}

export function Welcome({ width, height, bottom, onDone, onClose, again }) {
  const [learner, change] = useStored('learner'), [settings] = useStored('settings');
  const [step, setStep] = useState('class'), [grade, setGrade] = useState(null), [rating, setRating] = useState(null);
  const [at, setAt] = useState(0), [answers, setAnswers] = useState([]), scroller = useRef(null);
  const child = isEasy(grade), way = useMemo(() => wayFor({ grade, part: 0 }), [grade]);
  const round = useMemo(() => (step !== 'test' ? [] : buildTest(testLessons(rating, way.lessons).map((l) => way.key(l.key)), TEST(grade), number(grade) >= 0 ? keyFor('school', grade) : null)), [step === 'test', grade, rating]);
  const [result, setResult] = useState(null);

  const ask = {
    class: again ? 'Which class are you in now?' : 'Tell me about yourself! Which class are you in?',
    rate: child ? 'How much do you know about robots that learn?' : grade === NONE ? 'How much do you know about AI already?' : `How much do you know already, about AI and the maths of ${nameOf(grade).toLowerCase()}?`,
    test: at === 0 ? 'Now a small test, just to see. It is fine not to know!' : 'And the next one.',
    done: 'I have noted it all. Here is where you begin.',
  }[step];
  // He asks aloud too. During the test the question itself is read to the younger ones.
  useEffect(() => {
    if (settings.sound && step !== 'test') say(spoken(ask), settings);
    return hush;
  }, [step]);
  useEffect(() => { if (scroller.current) scroller.current.scrollTo({ y: 0, animated: false }); }, [step, at]);

  const lines = [grade && (grade === NONE ? 'Not at school' : nameOf(grade)), rating !== null && `Knows ${rating} out of 10`, result && `Test: ${result.right} of ${result.of} right`].filter(Boolean);
  const finish = (part, test) => { setResult(test ? { ...test, part } : null); change({ grade, rating: rating === null ? 0 : rating, part, test }); };
  const next = () => {
    if (at < round.length - 1) { setAt(at + 1); return; }
    const right = round.filter((x, i) => x.options[answers[i]].right).length;
    finish(placement(rating, right, round.length), { right, of: round.length });
    setStep('done');
  };
  const skip = () => { finish(0, null); setStep('done'); };
  const part = result ? result.part : 0, first = way.lessons[startAt(part, way.lessons)], tile = Math.floor((Math.min(width, 520) - 32 - 3 * 8) / 4);

  return (
    <View style={{ flex: 1, backgroundColor: VIOLET }}>
      <ScrollView ref={scroller} contentContainerStyle={{ width: Math.min(width, 520), alignSelf: 'center', paddingHorizontal: 16, paddingTop: 12, paddingBottom: bottom + 24 }}>
        <View style={{ minHeight: 44, flexDirection: 'row', justifyContent: 'space-between' }}>
          {step === 'rate' || onClose ? <Pressable onPress={() => { if (step === 'rate') { setRating(null); setGrade(null); setStep('class'); } else onClose(); }} accessibilityRole="button" style={{ minHeight: 44, minWidth: 60, justifyContent: 'center' }}><Text style={{ color: '#ffffff', fontSize: 17, fontWeight: '700' }}>‹ Back</Text></Pressable> : <View />}
        </View>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          <Mascot key={step} pose={step === 'class' ? 'wave' : step === 'done' ? 'cap' : 'note'} size={step === 'test' ? 96 : Math.min(150, height * 0.2)} />
          <View style={{ flex: 1, gap: 8 }}>
            <View style={{ backgroundColor: '#ffffff', borderRadius: 18, paddingHorizontal: 14, paddingVertical: 11 }}><Text accessibilityRole="header" accessibilityLiveRegion="polite" style={{ color: NIGHT, fontSize: 18, lineHeight: 24, fontWeight: '800' }}>{ask}</Text></View>
            {step !== 'test' && <Notes lines={lines} />}
          </View>
        </View>

        {step === 'class' && (
          <Rise when style={{ marginTop: 18 }}>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
              {CLASSES.map((g) => (
                <Pressable key={g} onPress={() => { setGrade(g); setStep('rate'); }} accessibilityRole="button" accessibilityLabel={nameOf(g)}
                  style={({ pressed }) => ({ width: g === 'kg' ? 2 * tile + 8 : tile, height: 62, borderRadius: 16, alignItems: 'center', justifyContent: 'center', backgroundColor: again && learner.grade === g ? YELLOW : '#ffffff', transform: [{ scale: pressed ? 0.94 : 1 }] })}>
                  <Text style={{ color: NIGHT, fontSize: 25, fontWeight: '800' }}>{g === 'kg' ? 'KG' : g}</Text>
                </Pressable>
              ))}
            </View>
            <Big quiet title="I am not at school" onPress={() => { setGrade(NONE); setStep('rate'); }} />
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, marginTop: 14, textAlign: 'center' }}>Your answers stay on this device.</Text>
          </Rise>
        )}

        {step === 'rate' && (
          <Rise when style={{ marginTop: 18 }}>
            <Text style={{ color: '#ffffff', fontSize: 15, lineHeight: 21 }}>0 is nothing yet, 10 is a lot.</Text>
            <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 8 }}>
              {FACES.map((face, n) => {
                const on = rating === n;
                return (
                  <Pressable key={n} onPress={() => setRating(n)} role="radio" aria-checked={on} aria-label={`${n} out of 10`}
                    style={{ width: tile, height: 62, borderRadius: 16, flexDirection: 'row', gap: 5, alignItems: 'center', justifyContent: 'center', backgroundColor: on ? YELLOW : '#ffffff' }}>
                    <Text style={{ color: NIGHT, fontSize: 23, fontWeight: '800' }}>{n}</Text><Text style={{ fontSize: 20 }}>{face}</Text>
                  </Pressable>
                );
              })}
            </View>
            {rating !== null && <Big title={`Start the test: ${TEST(grade)} questions`} onPress={() => { hush(); setStep('test'); }} />}
            <Big quiet title="No test. Start with the first lesson" onPress={skip} />
          </Rise>
        )}

        {step === 'test' && round[at] && (
          <Rise key={at} when style={{ marginTop: 14, backgroundColor: LIGHT.page, borderRadius: 20, padding: 14 }}>
            <Text style={{ color: LIGHT.soft, fontSize: 14, fontWeight: '700' }}>Question {at + 1} of {round.length}</Text>
            <Question grade={grade} question={round[at]} picked={answers[at]} choose={(i) => setAnswers((list) => { if (list[at] !== undefined) return list; const copy = list.slice(); copy[at] = i; return copy; })} c={LIGHT} />
            {answers[at] !== undefined && <Big title={at === round.length - 1 ? 'See where I begin' : 'Next question'} onPress={next} />}
            {answers[at] === undefined && <Pressable onPress={skip} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', alignItems: 'center', marginTop: 8 }}><Text style={{ color: LIGHT.accent, fontSize: 15, fontWeight: '700' }}>Skip the test</Text></Pressable>}
          </Rise>
        )}

        {step === 'done' && (
          <Rise when style={{ marginTop: 18, backgroundColor: LIGHT.page, borderRadius: 20, padding: 16 }}>
            <Text style={{ color: LIGHT.soft, fontSize: 15, lineHeight: 21 }}>{part === 0 ? 'You begin with the first lesson:' : part === 1 ? 'You know something already, so you begin a bit further on:' : 'You know a lot already, so you begin at a high level:'}</Text>
            <View style={{ flexDirection: 'row', alignItems: 'center', gap: 12, marginTop: 6 }}>
              <Prop name={{ basics: 'medal', school: 'mix' }[first.key] || first.key} size={96} />
              <View style={{ flex: 1 }}>
                <Text style={{ color: LIGHT.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>{first.name}</Text>
                <Text style={{ color: LIGHT.soft, fontSize: 15, lineHeight: 20 }}>{first.about}</Text>
              </View>
            </View>
            {part > 0 && <Text style={{ color: LIGHT.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>The lessons before it stay open for you.</Text>}
            <Big title={isSmall(grade) ? 'Let us go!' : 'Start this lesson'} onPress={() => onDone(first.key)} />
            <Pressable onPress={() => onDone(null)} accessibilityRole="button" style={{ minHeight: 48, justifyContent: 'center', alignItems: 'center', marginTop: 6 }}><Text style={{ color: LIGHT.accent, fontSize: 16, fontWeight: '700' }}>See all lessons first</Text></Pressable>
          </Rise>
        )}
      </ScrollView>
    </View>
  );
}
