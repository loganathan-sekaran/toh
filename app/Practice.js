// The Quiz tab: a round of questions in a fresh order, with an explanation after each
// answer, a score at the end, and as many rounds as you like.
import { useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, Pressable, ScrollView, Text, View } from 'react-native';
import { buildRound, hasMore } from './practice';
import { Button, Heading, styles } from './ui';
import { Mascot } from './Mascot';
import { passed } from './path';
import { useStored } from './store';
import { useJourney } from './useJourney';

export function Practice({ lesson, c, toIdeas }) {
  const [round, setRound] = useState(() => buildRound(lesson));
  const [at, setAt] = useState(0);
  const [answers, setAnswers] = useState([]); // the choice made on each question so far
  const [progress, change] = useStored('progress'), { learned } = useJourney();
  const scroller = useRef(null);
  const again = () => { setRound(buildRound(lesson)); setAt(0); setAnswers([]); };
  useEffect(() => { if (scroller.current) scroller.current.scrollTo({ y: 0, animated: false }); }, [at, round]);

  // A finished round is remembered if it is the best so far.
  useEffect(() => {
    if (at < round.length) return;
    learned();
    const right = round.filter((question, i) => question.options[answers[i]].right).length, best = progress[lesson];
    if (!best || right / round.length > best.right / best.of) change({ [lesson]: { right, of: round.length } });
  }, [at]);

  let body;
  if (at >= round.length) {
    const missed = round.filter((question, i) => !question.options[answers[i]].right);
    const right = round.length - missed.length, ideas = [...new Set(missed.map((question) => question.idea))];
    body = (
      <>
        <Mascot pose={passed({ right, of: round.length }) ? 'cap' : 'read'} size={150} style={{ alignSelf: 'center', marginBottom: 8 }} />
        <Heading c={c}>{right === round.length ? 'All correct' : `${right} of ${round.length} correct`}</Heading>
        <Text style={[styles.body, { color: c.ink }]}>
          {ideas.length > 0 ? `Worth another look in Ideas: ${ideas.join(', ')}.`
            : hasMore(lesson) ? 'Every answer was right. A new round brings different questions, and some come with new numbers.'
              : 'Every answer was right. A new round asks these again in a different order.'}
        </Text>
        <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
          <Button c={c} main title="Practise again" onPress={again} />
          {ideas.length > 0 && <Button c={c} title="Go to Ideas" onPress={toIdeas} />}
        </View>
      </>
    );
  } else {
    const question = round[at], picked = answers[at], answered = picked !== undefined, correct = answered && !!question.options[picked].right;
    // Only the first choice counts, however fast the taps come.
    const choose = (i) => setAnswers((list) => {
      if (list[at] !== undefined) return list;
      const said = question.options[i].right ? 'Correct.' : 'Not quite.';
      AccessibilityInfo.announceForAccessibility(`${said} ${question.options[i].why}`);
      const next = list.slice();
      next[at] = i;
      return next;
    });
    body = (
      <>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          {!answered && <Mascot key={at} pose="think" size={60} />}
          <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Question {at + 1} of {round.length}</Text>
        </View>
        <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 18, lineHeight: 25, fontWeight: '800', marginTop: 4 }}>{question.ask}</Text>
        <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 12 }}>
          {question.options.map((option, i) => {
            const mine = picked === i, show = answered && (mine || option.right);
            const edge = !answered ? c.soft : option.right ? c.best : mine ? c.circles : c.line;
            return (
              <Pressable key={option.text} onPress={() => choose(i)} role="radio" aria-checked={mine} aria-disabled={answered}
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
            <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
            <Mascot pose={correct ? 'idea' : 'oops'} size={80} />
            <Text style={{ flex: 1, color: c.ink, fontSize: 16, fontWeight: '800' }}>
              {correct ? '✓ Correct.' : '✕ Not quite. The right answer is marked, with the reason.'}
            </Text>
            </View>
            <View style={styles.buttons}>
              <Button c={c} main grow title={at === round.length - 1 ? 'See my score' : 'Next question'} onPress={() => setAt(at + 1)} />
            </View>
          </View>
        )}
      </>
    );
  }
  return (
    <ScrollView ref={scroller} style={{ flex: 1 }} contentContainerStyle={{ paddingHorizontal: 16, paddingTop: 14, paddingBottom: 16 }}>{body}</ScrollView>
  );
}
