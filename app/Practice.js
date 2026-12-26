// The Quiz tab: a round of questions in a fresh order, with an explanation after each
// answer, a score at the end, and as many rounds as you like.
import { useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, Pressable, ScrollView, Text, View } from 'react-native';
import { buildMix, buildRound, hasMore } from './practice';
import { POINTS, askKey, dayName, isPaid } from './core/journey';
import { Button, Heading, styles } from './ui';
import { Mascot } from './Mascot';
import { Prop } from './Prop';
import { passed } from './path';
import { useStored } from './store';
import { useJourney } from './useJourney';

// `lesson` is a lesson's key, or 'mix' for the daily mix from all lessons practised so far.
export function Practice({ lesson, c, toIdeas }) {
  const { journey, learned, answer } = useJourney(), [progress, change] = useStored('progress'), mix = lesson === 'mix';
  const make = () => (mix ? buildMix(journey.missed, Object.keys(progress)) : buildRound(lesson));
  const [round, setRound] = useState(make);
  const [at, setAt] = useState(0);
  const [answers, setAnswers] = useState([]); // the choice made on each question so far
  const [earned, setEarned] = useState([]); // the points for each answer so far
  const scroller = useRef(null);
  const again = () => { setRound(make()); setAt(0); setAnswers([]); setEarned([]); };
  // Each answer is worth points once, and a wrong one comes back in the daily mix.
  useEffect(() => {
    if (answers.length === 0) return;
    const question = round[answers.length - 1], right = !!question.options[answers[answers.length - 1]].right;
    setEarned((list) => [...list, right && !isPaid(journey, askKey(question.from), dayName(new Date())) ? POINTS.right : 0]);
    answer(question.from, right);
  }, [answers.length]);
  useEffect(() => { if (scroller.current) scroller.current.scrollTo({ y: 0, animated: false }); }, [at, round]);

  const perfectPaid = useRef(false); // whether this round brings the points for a perfect one
  // A finished round is remembered if it is the best so far.
  useEffect(() => {
    if (at < round.length) return;
    const right = round.filter((question, i) => question.options[answers[i]].right).length, best = progress[lesson];
    perfectPaid.current = right === round.length && !isPaid(journey, `perfect-${lesson}`, dayName(new Date()));
    learned(right === round.length ? POINTS.perfect : 0, `perfect-${lesson}`);
    if (mix) return;
    if (!best || right / round.length > best.right / best.of) change({ [lesson]: { right, of: round.length } });
  }, [at]);

  let body;
  if (at >= round.length) {
    const missed = round.filter((question, i) => !question.options[answers[i]].right);
    const right = round.length - missed.length, ideas = [...new Set(missed.map((question) => question.idea))];
    const sum = earned.reduce((a, b) => a + b, 0) + (perfectPaid.current ? POINTS.perfect : 0);
    body = (
      <>
        <View style={{ flexDirection: 'row', alignItems: 'flex-end', justifyContent: 'center', gap: 6, marginBottom: 8 }}>
          <Mascot pose={passed({ right, of: round.length }) ? 'cap' : 'note'} size={150} />
          {passed({ right, of: round.length }) && <Prop name={right === round.length ? 'trophy' : 'chest'} size={110} />}
        </View>
        <Heading c={c}>{right === round.length ? 'All correct' : `${right} of ${round.length} correct`}</Heading>
        {sum > 0 && <Text style={{ color: c.best, fontSize: 18, fontWeight: '800', marginTop: 4 }}>+{sum} points</Text>}
        {sum === 0 && right > 0 && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Each question pays once a day. Tomorrow it counts again.</Text>}
        <Text style={[styles.body, { color: c.ink }]}>
          {mix ? (ideas.length > 0 ? 'What you missed comes back in another mix.' : 'Every answer was right. The questions you missed before are off the list.') : ideas.length > 0 ? `Worth another look in Ideas: ${ideas.join(', ')}. I have noted what you missed for your Daily mix.`
            : hasMore(lesson) ? 'Every answer was right. A new round brings different questions, and some come with new numbers.'
              : 'Every answer was right. A new round asks these again in a different order.'}
        </Text>
        <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
          <Button c={c} main title="Practise again" onPress={again} />
          {ideas.length > 0 && !mix && <Button c={c} title="Go to Ideas" onPress={toIdeas} />}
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
          <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Question {at + 1} of {round.length}{question.again ? '. You missed this one before' : ''}</Text>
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
              {correct ? `✓ Correct.${earned[at] ? ` +${earned[at]} points` : ''}` : '✕ Not quite. The right answer is marked, with the reason.'}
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
