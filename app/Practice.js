// The Quiz tab: a round of questions in a fresh order, with an explanation after each
// answer, a score at the end, and as many rounds as you like.
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { buildRound } from './practice';
import { Button, Heading, styles } from './ui';

export function Practice({ lesson, c, toIdeas }) {
  const [round, setRound] = useState(() => buildRound(lesson));
  const [at, setAt] = useState(0);
  const [picked, setPicked] = useState(null); // the choice made on this question
  const [missed, setMissed] = useState([]); // ideas behind the questions answered wrongly
  const again = () => { setRound(buildRound(lesson)); setAt(0); setPicked(null); setMissed([]); };

  if (at >= round.length) {
    const right = round.length - missed.length, ideas = [...new Set(missed)];
    return (
      <View style={styles.block}>
        <Heading c={c}>{right === round.length ? 'All correct' : `${right} of ${round.length} correct`}</Heading>
        <Text style={[styles.body, { color: c.ink }]}>
          {ideas.length === 0 ? 'Every answer was right. A new round brings different questions, and some come with new numbers.'
            : `Worth another look in Ideas: ${ideas.join(', ')}.`}
        </Text>
        <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
          <Button c={c} main title="Practise again" onPress={again} />
          {ideas.length > 0 && <Button c={c} title="Go to Ideas" onPress={toIdeas} />}
        </View>
      </View>
    );
  }

  const question = round[at], answered = picked !== null, correct = answered && !!question.options[picked].right;
  const choose = (i) => {
    if (answered) return;
    setPicked(i);
    if (!question.options[i].right) setMissed((list) => [...list, question.idea]);
  };
  return (
    <View style={styles.block}>
      <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Question {at + 1} of {round.length}</Text>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 18, lineHeight: 25, fontWeight: '800', marginTop: 4 }}>{question.ask}</Text>
      <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 12 }}>
        {question.options.map((option, i) => {
          const mine = picked === i, show = answered && (mine || option.right);
          const edge = !answered ? c.line : option.right ? c.best : mine ? c.circles : c.line;
          return (
            <Pressable key={option.text} onPress={() => choose(i)} disabled={answered} role="radio" aria-checked={mine}
              style={{ borderRadius: 12, borderWidth: 2, borderColor: edge, padding: 12, minHeight: 48, justifyContent: 'center', backgroundColor: show ? c.panel : 'transparent' }}>
              <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: mine ? '800' : '400' }}>
                {answered && option.right ? '✓ ' : answered && mine ? '✕ ' : ''}{option.text}
              </Text>
              {show && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 4 }}>{option.why}</Text>}
            </Pressable>
          );
        })}
      </View>
      {answered && (
        <View style={{ marginTop: 12 }}>
          <Text accessibilityLiveRegion="polite" style={{ color: correct ? c.best : c.circles, fontSize: 16, fontWeight: '800' }}>
            {correct ? 'Correct.' : 'Not quite. The right answer is marked, with the reason.'}
          </Text>
          <View style={styles.buttons}>
            <Button c={c} main grow title={at === round.length - 1 ? 'See my score' : 'Next question'} onPress={() => { setAt(at + 1); setPicked(null); }} />
          </View>
        </View>
      )}
    </View>
  );
}
