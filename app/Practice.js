// The Quiz tab: a round of questions in a fresh order, with an explanation after each
// answer, a score at the end, and as many rounds as you like.
import { Bar, Shift, useShift } from './Motion';
import { resultSound } from './core/transitions';
import { useContext, useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, Pressable, ScrollView, Text, View } from 'react-native';
import { useBusy } from './calm';
import { CONCEPTS } from './concepts';
import { buildChallenge, buildMix, buildRound, hasChallenge, hasMore } from './practice';
import { challenged } from './core/journey';
import { adviceOf, askedOf, enough, starsOf, starsText } from './core/stars';
import { Stars } from './Stars';
import { ReadPage, useReadAloud } from './ReadAloud';
import { listWords, sentences } from './core/pageWords';
import { onAsk, taken } from './asks';
import { useFlow } from './useFlow';
import { labPassed } from './core/labs';
import { OWED } from './core/owed';
import { useOwed } from './useOwed';
import { labsOf } from './labs';
import { POINTS, askKey, dayName, worth } from './core/journey';
import { dayText, ideasToRead, kept, missed as missedIn, opensAt, sound as shown, wasRight } from './core/review';
import { Button, Heading, styles } from './ui';
import { Icon, Mascot, OnScreen } from './Mascot';
import { gradeOf, isEasy, isSmall, questionsIn, spoken } from './classes';
import { canSpeak, hush, say } from './narrator';
import { useName } from './useName';
import { useWay } from './useWay';
import { Prop, hasProp } from './Prop';
import { passed } from './path';
import { restart } from './Concepts';
import { Retake } from './Retake';
import { retakeOf } from './core/retake';
import { OpenLesson } from './Shell';
import { sound, soundsOn } from './sounds';
import { FirstTry } from './FirstTry';
import { useStored } from './store';
import { useJourney } from './useJourney';

// One question with its choices, lettered A, B, C. A tap only chooses, and can be changed: `chosen`
// is the choice so far. `picked` is the answer once it has been checked. Without `reveal`, a wrong
// answer does not give the right one away, because the question is asked once more later.
// The speaker button reads the question and its choices aloud, as often as it is pressed, and then the
// verdict. Whether that also happens by itself is a setting, and then a choice is read out when it is tapped. Left alone, only the younger classes hear it.
const LETTERS = 'ABCD';
// `label` says which question this is. The speaker button stands at the end of that line. `lead` is drawn
// before the line, and `between` between the line and the question. `retake` are the words that say that the
// question was missed and comes back (see core/retake.js): they stand above it, and are read out before it.
export function Question({ question, picked, chosen = null, onChosen, c, grade, reveal = true, quiet = false, explain = null, label, lead = null, retake = null, between = null }) {
  const { hi } = useName();
  const answered = picked !== undefined;
  // What is read: the question and its lettered answers, and after Check the verdict and its reason.
  const words = () => {
    const choices = question.options.map((o) => spoken(o.text)).filter(Boolean);
    return answered ? `${question.options[picked].right ? 'Correct.' : 'Not quite.'} ${spoken(question.options[picked].why)}` : `${retake ? `${retake.title} ` : ''}${spoken(question.ask)} ${choices.length === question.options.length ? choices.map((text, i) => `${LETTERS[i]}: ${text}${/[.?!]$/.test(text) ? '' : '.'}`).join(' ') : ''}`;
  };
  // the sound for the answer first, then his words. A quiz that is looked at again is read only when asked
  const { buttons, speak, auto } = useReadAloud({ text: words, when: [question, answered], c, grade, quiet, wait: answered && soundsOn() ? 650 : 0, hint: answered ? 'Reads the verdict and its reason' : 'Reads the question and its answers' });
  useEffect(() => { if (answered && !quiet) sound(question.options[picked].right ? 'right' : 'wrong'); }, [answered]);
  const big = isSmall(grade);
  return (
    <>
      {retake && <Retake words={retake} c={c} />}
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
        {lead}
        <View style={{ flex: 1 }}>
          <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>{label}</Text>
        </View>
        {/* the speed, and the one speaker button with its three states: see ReadAloud.js */}
        {buttons}
      </View>
      {between}
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 4 }}>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: big ? 23 : 18, lineHeight: big ? 31 : 25, fontWeight: '800' }}>{question.ask}</Text>
      </View>
      <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 12 }}>
        {question.options.map((option, i) => {
          const mine = answered ? picked === i : chosen === i, right = option.right && (reveal || mine), show = answered && (mine || right);
          const edge = !answered ? (mine ? c.accent : c.soft) : right ? c.best : mine ? c.circles : c.line;
          return (
            <Pressable key={option.text} onPress={() => { if (!answered && chosen !== i) { sound('pick'); onChosen(i); if (auto) speak(`${LETTERS[i]}: ${spoken(option.text)}`); } }} role="radio" aria-checked={mine} aria-disabled={answered}
              style={{ flexDirection: 'row', alignItems: 'flex-start', gap: 10, borderRadius: 12, borderWidth: mine && !answered ? 3 : 2, borderColor: edge, padding: mine && !answered ? 11 : 12, minHeight: big ? 60 : 48, backgroundColor: show || mine ? c.panel : 'transparent' }}>
              <View style={{ width: big ? 34 : 28, height: big ? 34 : 28, borderRadius: 17, alignItems: 'center', justifyContent: 'center', backgroundColor: mine && !answered ? c.accent : c.panel, borderWidth: 1.5, borderColor: mine && !answered ? c.accent : c.soft }}>
                <Text style={{ color: mine && !answered ? c.onAccent : c.ink, fontSize: big ? 17 : 14, fontWeight: '800' }}>{LETTERS[i]}</Text>
              </View>
              <View style={{ flex: 1, alignSelf: 'center' }}>
                <Text style={{ color: c.ink, fontSize: big ? 21 : 16, lineHeight: big ? 29 : 22, fontWeight: mine ? '800' : '400' }}>
                  {answered && right ? '✓ ' : answered && mine ? '✕ ' : ''}{option.text}
                </Text>
                {show && <Text style={{ color: c.soft, fontSize: big ? 17 : 15, lineHeight: big ? 24 : 21, marginTop: 4 }}>{option.why}</Text>}
              </View>
            </Pressable>
          );
        })}
      </View>
      {answered && explain && (
        <Pressable onPress={explain.go} accessibilityRole="button" accessibilityLabel={`See where this is explained: ${explain.term}`}
          style={({ pressed }) => ({ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 14, marginTop: 10, justifyContent: 'center', backgroundColor: c.panel, borderWidth: 1.5, borderColor: c.line, opacity: pressed ? 0.8 : 1 })}>
          <Text style={{ color: c.accent, fontSize: big ? 17 : 15, fontWeight: '800' }}>See where this is explained: {explain.term} ›</Text>
        </Pressable>
      )}
    </>
  );
}

const againTitle = (n) => (n === 1 ? 'Try the missed one again' : `Try the ${n} missed ones again`);

// `lesson` is a lesson's key, or 'mix' for the daily mix from all lessons practised so far.
export function Practice({ lesson: name, c, toIdeas, toTrain, toLab, active, onOver }) {
  const { called, hi } = useName(), way = useWay(), mix = name === 'mix', lesson = mix ? name : way.key(name);
  const { journey, learned, answer, firstRun } = useJourney(), [progress, change] = useStored('progress');
  // The last quiz of this lesson is kept, to look at again. `looking` is the question shown of it, or null.
  const [quizzes, keepQuiz] = useStored('quizzes'), seen = !mix && shown(quizzes[lesson]) ? quizzes[lesson] : null, [looking, setLooking] = useState(null);
  // `hard`: the challenge quiz of the lesson is being taken, not its own. It pays double, keeps a score
  // of its own, and changes nothing about the lesson's quiz.
  const [hard, setHard] = useState(false), [challenges, keepChallenges] = useStored('challenges'), times = hard ? 2 : 1;
  const make = (tough = hard) => (tough ? buildChallenge(lesson) : mix ? buildMix(journey.missed.filter((m) => gradeOf(m.lesson) === way.grade), Object.keys(progress).filter((l) => gradeOf(l) === way.grade), Math.random, questionsIn(way.grade), way.known) : buildRound(lesson, undefined, undefined, way.known));
  const [round, setRound] = useState(make);
  const [at, setAt] = useState(0);
  const [answers, setAnswers] = useState([]); // the choice made on each question so far
  const [earned, setEarned] = useState([]); // the points for each answer so far
  const [onward, setOnward] = useState(false); // after the score: the screen with what comes next
  const paidPerfect = useRef(0); // the points this round brings for being perfect
  const scroller = useRef(null), openLesson = useContext(OpenLesson), here = useContext(OnScreen), [settings] = useStored('settings');
  // What is chosen but not yet checked. When the round is through, the questions that were missed come once
  // more, and from the score they can be tried again as often as it takes. What is right then counts in full.
  // `redo` holds the places of the questions of such a turn, `rat` which of them is shown, `tried` the
  // choices in it, and `later` the last choice for every question that was tried again.
  const [chosen, setChosen] = useState(null), [redo, setRedo] = useState([]), [rat, setRat] = useState(0), [tried, setTried] = useState([]), [later, setLater] = useState({}), [extra, setExtra] = useState(0), [feat, setFeat] = useState(null);
  const last = (i) => (later[i] !== undefined ? later[i] : answers[i]), isGood = (i, pick) => pick !== undefined && !!round[i].options[pick].right;
  const firstMissed = round.map((question, i) => i).filter((i) => answers[i] !== undefined && !isGood(i, answers[i])), still = firstMissed.filter((i) => !isGood(i, last(i)));
  const retrying = at >= round.length && redo.length > 0, over = at >= round.length && !retrying;
  const [shift, go] = useShift(); // how the next screen of the quiz comes: a question, the score, what comes after it
  const tryAgain = (places) => { go('retry'); setRedo(places); setRat(0); setTried([]); setChosen(null); setOnward(false); };
  const restartQuiz = (tough) => { go('retry'); again(tough); };
  const again = (tough = hard) => { setLooking(null); setHard(tough); setRound(make(tough)); setAt(0); setAnswers([]); setEarned([]); setChosen(null); setRedo([]); setRat(0); setTried([]); setLater({}); setExtra(0); setFeat(null); paidPerfect.current = 0; };
  // Each answer is worth points once, and a wrong one comes back in the daily mix.
  useEffect(() => {
    if (answers.length === 0) return;
    const question = round[answers.length - 1], right = !!question.options[answers[answers.length - 1]].right;
    setEarned((list) => [...list, right ? worth(journey, times * POINTS.right, dayName(new Date()), askKey(question.from)) : 0]);
    answer(question.from, right, times);
    // the very first run of this quiz: one miss settles it, and else its last answer
    if (!mix && (!right || answers.length === round.length)) setFeat(firstRun(`${hard ? 'deep' : 'quiz'} ${lesson}`, right && firstMissed.length === 0, !!(hard ? challenges.best[lesson] : progress[lesson])));
  }, [answers.length]);
  useEffect(() => { if (scroller.current) scroller.current.scrollTo({ y: 0, animated: false }); }, [at, rat, round, looking]);
  // A quiz that is left in the middle is not kept: it begins again when the lesson is opened once more.
  useEffect(() => { if (active === false) { if (!over && (answers.length > 0 || chosen !== null)) again(); else setLooking(null); } }, [active]);
  useEffect(() => { if (over && onOver) onOver(); }, [over]);
  useBusy(here && active !== false && !over && (answers.length > 0 || chosen !== null)); // no celebration in the middle of a quiz

  // A finished round is remembered if it is the best so far.
  useEffect(() => {
    if (!over) return;
    const right = round.length - still.length, best = progress[lesson];
    sound(resultSound(right === round.length, passed({ right, of: round.length })));
    const bonus = hard ? `perfect-${lesson}!` : `perfect-${lesson}`;
    if (right === round.length) paidPerfect.current = worth(journey, times * POINTS.perfect, dayName(new Date()), bonus);
    learned(right === round.length ? times * POINTS.perfect : 0, bonus);
    if (hard) { keepChallenges(challenged(challenges, lesson, { right, of: round.length }, dayName(new Date()))); return; }
    if (mix) return;
    keepQuiz({ [lesson]: kept(round, round.map((question, i) => last(i)), dayName(new Date()), answers) });
    if (!best || right / round.length > best.right / best.of || (best.carried && right / round.length >= best.right / best.of)) change({ [lesson]: { right, of: round.length } });
  }, [over]);
  useEffect(() => { setOnward(false); }, [over, round]);

  // When the quiz is over, the way goes on with the next lesson.
  // The next lesson opens when this one has the stars that are asked for (see core/stars.js).
  const score = { right: round.filter((question, i) => isGood(i, last(i))).length, of: round.length }, need = askedOf(settings);
  const good = over && !hard && (mix ? passed(score) : enough(score, need) || enough(progress[lesson], need));
  // A lesson also asks for the training of its model, or for two stars in one of its labs, before the next lesson opens.
  const [labs] = useStored('labs'), labIds = labsOf(name).map((lab) => lab.id), { owed, next: nextOf } = useOwed(), owes = mix ? null : owed(name), coming = mix ? null : nextOf(name);
  const following = good && !owes && openLesson ? coming : null;
  // The deep dive quiz opens when the quiz and the labs of the lesson are done (see core/flow.js).
  const flow = useFlow(mix ? 'basics' : name), deep = flow.steps.find((step) => step.key === 'deep'), train = flow.steps.find((step) => step.key === 'train'), offered = !mix && flow.open.deep;
  // The menu of the lesson can ask for the deep dive.
  const wish = useRef(null); wish.current = () => { if (!mix && taken(name) === 'deep' && flow.open.deep) again(true); };
  useEffect(() => { wish.current(); return onAsk(() => wish.current()); }, []);
  useEffect(() => {
    if (!good || !following || !here || !settings.sound || !canSpeak) return undefined;
    const timer = setTimeout(() => say(spoken(`${hi('Well done.')} The next lesson is: ${following.name}`), settings), soundsOn() ? 1600 : 300);
    return () => { clearTimeout(timer); hush(); };
  }, [good, here]);

  // The part of the lesson where a question is explained: its idea, and the way there.
  const explained = (question) => {
    const ideas = !mix && CONCEPTS[lesson], index = ideas && question.idea ? ideas.findIndex((k) => k.term === question.idea) : -1;
    return index >= 0 && openLesson ? { term: question.idea, go: () => openLesson(name, index) } : null;
  };
  const look = (i) => { if (i === looking) return; go(i > looking ? 'turn' : 'unturn'); setLooking(i); };
  let body, foot = null;
  if (looking !== null && seen) {
    // The last quiz, one question on each page, as it was answered. Nothing here counts or pays.
    const item = seen.items[looking], wrong = missedIn(seen), ideas = ideasToRead(seen), best = progress[lesson];
    body = (
      <>
        <Heading c={c}>Your last quiz</Heading>
        <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>
          {seen.right} of {seen.of} correct{dayText(seen.day) ? `, on ${dayText(seen.day)}` : ''}.{best && best.right / best.of > seen.right / seen.of ? ` Your best stays ${best.right} of ${best.of}.` : ''}
          {wrong.length === 0 ? ' Nothing was missed.' : ideas.length ? ` To do better, read again: ${ideas.join(', ')}.` : ''}
        </Text>
        <View accessibilityRole="tablist" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
          {seen.items.map((one, i) => {
            const ok = wasRight(one), on = i === looking;
            return (
              <Pressable key={i} onPress={() => look(i)} role="tab" aria-selected={on} accessibilityLabel={`Question ${i + 1}, ${ok ? 'right' : 'missed'}`}
                style={{ minWidth: 44, height: 44, borderRadius: 22, alignItems: 'center', justifyContent: 'center', borderWidth: on ? 3 : 2, borderColor: ok ? c.best : c.circles, backgroundColor: on ? (ok ? c.best : c.circles) : c.panel }}>
                <Text style={{ color: on ? c.page : c.ink, fontSize: 15, fontWeight: '800' }}>{ok ? '✓' : '✕'} {i + 1}</Text>
              </Pressable>
            );
          })}
        </View>
        <View style={{ height: 12 }} />
        <Question key={`seen-${looking}`} label={`Question ${looking + 1} of ${seen.of}. ${wasRight(item) ? (item.first === undefined ? 'You got it right.' : `You got it right on another try. At first you chose: ${item.options[item.first].text}`) : 'You missed this one.'}`} grade={way.grade} question={item} picked={item.picked} c={c} reveal quiet explain={explained(item)} />
      </>
    );
    foot = (
      <View style={styles.buttons}>
        <Button c={c} title="‹ Before" disabled={looking === 0} onPress={() => look(looking - 1)} />
        {looking < seen.of - 1 ? <Button c={c} main grow title="Next ›" onPress={() => look(looking + 1)} /> : <Button c={c} main grow title="Close the review" onPress={() => { go('close'); setLooking(null); }} />}
      </View>
    );
  } else if (over) {
    const missed = still.map((i) => round[i]), caught = firstMissed.length - still.length;
    const right = round.length - missed.length, ideas = [...new Set(missed.map((question) => question.idea).filter(Boolean))];
    const sum = earned.reduce((a, b) => a + b, 0) + extra + paidPerfect.current;
    // The way on stays at the bottom of the screen, below what scrolls.
    // What is still missed can be put right at once, and then it counts in full.
    foot = !onward ? <View style={{ marginTop: 8, gap: 8 }}>
      {still.length > 0 && <Button c={c} main title={againTitle(still.length)} onPress={() => tryAgain(still)} />}
      <Button c={c} main={still.length === 0} title="Continue ›" onPress={() => { go('rise'); setOnward(true); }} />
    </View> : following ? (
          <Pressable onPress={() => openLesson(following.key)} accessibilityRole="button" accessibilityLabel={`Next lesson: ${following.name}`}
            style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 18, padding: 8, marginTop: 8, backgroundColor: good ? c.accent : c.panel, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
            <View style={{ width: 56, height: 56, borderRadius: 14, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>{hasProp(following.key) ? <Prop name={following.key} size={50} rounds={2} /> : <Mascot pose={following.pose || (following.key === 'school' ? 'read' : 'point')} size={50} />}</View>
            <View style={{ flex: 1 }}>
              <Text style={{ color: good ? c.onAccent : c.soft, fontSize: 14, fontWeight: '700' }}>Next lesson</Text>
              <Text style={{ alignSelf: 'flex-start', color: good ? c.onPop : c.ink, backgroundColor: good ? c.pop : 'transparent', borderRadius: 8, overflow: 'hidden', paddingHorizontal: good ? 8 : 0, paddingVertical: 2, fontSize: 21, lineHeight: 27, fontWeight: '800', marginTop: 2 }}>{following.name}</Text>
            </View>
            <Text style={{ color: good ? c.onAccent : c.ink, fontSize: 30, fontWeight: '800' }}>›</Text>
          </Pressable>
    ) : null;
    // What comes next, one step under the other and in their order: the quiz, then the labs, then what
    // goes deeper. A step that is not open yet says what opens it. The one step to take now stands out.
    const hasLabs = !mix && !way.easy && !!toLab && labIds.length > 0, labsDone = labIds.filter((id) => labPassed(labs.best[id])).length, wants = need === 1 ? 'one star' : need === 2 ? 'two stars' : 'three stars';
    const steps = hard ? [
      { icon: 'challenge', title: 'Take the deep dive again', note: 'Harder questions, double points.', state: 'open', go: () => restartQuiz() },
      { icon: 'quiz', title: 'Back to the lesson quiz', note: 'The quiz that earns the stars.', state: 'open', go: () => restartQuiz(false) },
    ] : [
      { icon: 'quiz', title: way.easy ? 'Play again' : mix ? 'Another mix' : 'Take the quiz again', note: mix ? 'A new mix of questions from your lessons.' : good ? `${starsText(starsOf(progress[lesson] || score))} so far. Your best score stays.` : `It needs ${wants} for the next lesson.`, state: good && !mix ? 'done' : 'now', go: () => restartQuiz() },
      !mix && !!toTrain && { icon: 'watch', title: 'Train the model', note: train.note, state: train.state === 'done' ? 'done' : good ? 'now' : 'open', go: toTrain },
      hasLabs && { icon: 'lab', title: 'Go to the labs', note: !good ? `Opens when the quiz has ${wants}.` : owes === 'lab' ? 'The next step: two stars in one lab.' : `${labsDone} of ${labIds.length} labs passed.`, state: !good ? 'locked' : owes === 'lab' ? 'now' : 'done', go: toLab },
      !mix && hasChallenge(way, lesson) && { icon: 'challenge', title: 'Take the deep dive quiz', note: offered ? 'Harder questions, double points.' : deep ? deep.note : '', state: offered ? 'open' : 'locked', go: () => { go('dive'); again(true); } },
      seen && { icon: 'watch', title: way.easy ? 'See my answers' : 'Review my answers', note: 'Each question as you answered it, with the reasons.', state: 'open', go: () => { go('open'); setLooking(opensAt(seen)); } },
    ].filter(Boolean);
    if (!mix) steps.push({ icon: 'ideas', title: way.easy ? 'Hear the story again' : 'Take the lesson again', note: 'From its first idea.', state: 'open', go: () => { restart(lesson); toIdeas(); } });
    if (!mix && !hard && !following && (owes || !good) && coming) steps.push({ icon: 'lock', title: 'Next lesson', note: !good ? `Opens when the quiz has ${wants}.`  : OWED[owes].then, state: 'locked' });
    const nextScreen = (
      <>
        <ReadPage c={c} grade={way.grade} when={['next']} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => listWords('What comes next', null, steps.map((step) => ({ name: step.title, note: step.note })))}><Heading c={c}>What comes next</Heading></ReadPage>
        {!hard && good && owes && <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: '800', marginTop: 6 }}>{OWED[owes].now}</Text>}
        {!mix && !hard && !good && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 6 }}>The next lesson opens with {wants}: {need === 3 ? 'every answer right' : need === 2 ? 'more than two thirds right' : 'more than a third right'}. Take the quiz again when you are ready.</Text>}
        <View style={{ gap: 8, marginTop: 12 }}>
          {steps.map((step) => {
            const locked = step.state === 'locked', now = step.state === 'now';
            return (
              <Pressable key={step.title} onPress={step.go} disabled={locked} accessibilityRole="button" accessibilityState={{ disabled: locked }} accessibilityLabel={`${step.title}. ${step.note}`}
                style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 64, borderRadius: 16, borderWidth: 2, borderColor: now ? c.accent : step.state === 'done' ? c.best : c.line, backgroundColor: now ? c.accent : c.panel, paddingHorizontal: 12, paddingVertical: 8, opacity: locked ? 0.55 : pressed ? 0.85 : 1 })}>
                <View style={{ width: 46, height: 46, borderRadius: 23, alignItems: 'center', justifyContent: 'center', backgroundColor: c.page }}><Icon name={locked ? 'lock' : step.icon} size={30} /></View>
                <View style={{ flex: 1 }}>
                  <Text style={{ color: now ? c.onAccent : c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{step.title}</Text>
                  <Text style={{ color: now ? c.onAccent : c.soft, fontSize: 14, lineHeight: 19 }}>{step.note}</Text>
                </View>
                <Text style={{ color: now ? c.onAccent : step.state === 'done' ? c.best : c.ink, fontSize: 22, fontWeight: '800' }}>{step.state === 'done' ? '✓' : locked ? '' : '›'}</Text>
              </Pressable>
            );
          })}
        </View>
        <Pressable onPress={() => { go('close'); setOnward(false); }} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', marginTop: 6 }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>‹ Back to my score</Text></Pressable>
      </>
    );
    // what the result means, in words
    const verdict = hard ? (missed.length === 0 ? 'Every answer was right, on questions that go beyond the lesson. That is real understanding.' : 'These questions go beyond the lesson. The reason under each answer says why, and the lesson gives the ground for it.')
            : way.easy ? (missed.length === 0 ? 'Every answer was right. You are a star!' : passed({ right, of: round.length }) ? 'Well done! Only one was wrong.' : 'Good try! Look at the story again, and then play once more.')
            : mix ? (missed.length > 0 ? 'What you missed comes back in another mix.' : firstMissed.length > 0 ? 'Every answer is right now. What you missed at first comes back in another mix.' : 'Every answer was right. The questions you missed before are off the list.') : missed.length > 0 ? `${ideas.length ? `Worth another look in Ideas: ${ideas.join(', ')}. ` : ''}I have noted what you missed for Fine-tuning, on the home screen.`
            : hasMore(lesson, way.known) ? 'Every answer was right. A new round brings different questions, and some come with new numbers.'
              : 'Every answer was right. A new round asks these again in a different order.';
    const advice = !mix && !hard && good ? adviceOf(starsOf(score), way.easy) : null;
    body = onward ? nextScreen : (
      <>
        <ReadPage c={c} grade={way.grade} when={['score']} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => sentences(right === round.length ? 'All correct' : `${right} of ${round.length} correct`, sum > 0 ? `${sum} points` : null, still.length > 0 ? `Try ${still.length === 1 ? 'the missed one' : 'the missed ones'} again now: you can still get full marks.` : null, spoken(verdict), advice)} />
        <View style={{ flexDirection: 'row', alignItems: 'flex-end', justifyContent: 'center', gap: 6, marginBottom: 8 }}>
          <Mascot pose={passed({ right, of: round.length }) ? 'cap' : 'note'} size={120} />
          {passed({ right, of: round.length }) && <Prop name={right === round.length ? 'trophy' : 'chest'} size={90} />}
        </View>
        {/* the score, large and in the middle */}
        <View accessible accessibilityLabel={`Your score: ${right} of ${round.length}`} style={{ alignItems: 'center', marginBottom: 6 }}>
          <Text style={{ color: passed({ right, of: round.length }) ? c.best : c.ink, fontSize: 64, lineHeight: 70, fontWeight: '800' }}>{right}<Text style={{ color: c.soft, fontSize: 34 }}> / {round.length}</Text></Text>
        </View>
        {!mix && !hard && (
          <Stars count={starsOf(score)} />
        )}
        {hard && <Text style={{ textAlign: 'center', color: c.accent, fontSize: 16, fontWeight: '800', marginBottom: 4 }}>Deep dive quiz</Text>}
        <View style={{ alignItems: 'center' }}><Heading c={c}>{right === round.length ? 'All correct' : `${right} of ${round.length} correct`}{called ? `, ${called}` : ''}</Heading></View>
        {sum > 0 && <Text style={{ color: c.best, fontSize: 22, fontWeight: '800', marginTop: 4, textAlign: 'center' }}>+{sum} points</Text>}
        {sum === 0 && right > 0 && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Each question pays once a day. Tomorrow it pays in full again.</Text>}
        {!!feat && <FirstTry feat={feat} c={c} />}
        {caught > 0 && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 4 }}>You put {caught} of {firstMissed.length} missed {firstMissed.length === 1 ? 'question' : 'questions'} right on another try. That counts in full.</Text>}
        {still.length > 0 && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 4 }}>Try {still.length === 1 ? 'the missed one' : 'the missed ones'} again now: you can still get full marks.</Text>}
        <Text style={[styles.body, { color: c.ink }]}>
          {verdict}
        </Text>
        {over && !mix && good && !following && !owes && <Text style={{ color: c.best, fontSize: 17, lineHeight: 23, fontWeight: '800', marginTop: 12 }}>{hi('You have finished every lesson.')}</Text>}
        {!!advice && <Text style={{ color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: '800', marginTop: 10 }}>{advice}</Text>}
        {hard && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>The deep dive quiz pays double and has a score of its own. It changes nothing about the lesson's quiz.</Text>}
      </>
    );
  } else {
    const index = retrying ? redo[rat] : at, question = round[index], picked = retrying ? tried[rat] : answers[at], answered = picked !== undefined, correct = answered && !!question.options[picked].right;
    // Nothing counts before "Check". Then the answer stands, however fast the taps come.
    const check = () => {
      if (chosen === null || answered) return;
      const option = question.options[chosen];
      AccessibilityInfo.announceForAccessibility(`${option.right ? 'Correct.' : 'Not quite.'} ${option.why}`);
      if (retrying) {
        setTried((list) => (list[rat] !== undefined ? list : [...list.slice(0, rat), chosen]));
        setLater((all) => ({ ...all, [index]: chosen }));
        if (option.right) { setExtra(extra + worth(journey, times * POINTS.right, dayName(new Date()), askKey(question.from))); answer(question.from, true, times, true); }
      }
      else setAnswers((list) => { if (list[at] !== undefined) return list; const next = list.slice(); next[at] = chosen; return next; });
    };
    const end = retrying ? rat === redo.length - 1 : at === round.length - 1, more = !retrying && end && firstMissed.length > 0;
    const next = () => {
      setChosen(null);
      if (retrying) { go(end ? 'reveal' : 'turn'); if (end) setRedo([]); else setRat(rat + 1); return; }
      if (more) tryAgain(firstMissed); // the missed ones come at once
      else go(end ? 'reveal' : 'turn');
      setAt(at + 1);
    };
    const total = retrying ? redo.length : round.length, done = (retrying ? rat : at) + (answered ? 1 : 0);
    // Check and Next stay at the bottom of the screen, so that they are never below the edge.
    foot = (
      <View style={styles.buttons}>
        {answered ? <Button c={c} main grow title={more ? againTitle(firstMissed.length) : end ? 'See my score' : 'Next question'} onPress={next} />
          : <Button c={c} main grow disabled={chosen === null} title={chosen === null ? 'Check' : `Check answer ${LETTERS[chosen]}`} onPress={check} />}
      </View>
    );
    body = (
      <>
        <Question key={`${index}-${retrying}`} grade={way.grade}
          lead={!answered ? <Mascot key={`${at}-${rat}`} pose="think" size={60} /> : null}
          label={retrying ? `Another try: question ${rat + 1} of ${redo.length}` : `${hard ? 'Deep dive question' : 'Question'} ${at + 1} of ${round.length}${question.again ? '. You missed this one before' : ''}`}
          retake={retrying ? retakeOf('question', { easy: way.easy }) : null}
          between={<>
        {seen && !hard && !retrying && at === 0 && !answered && (
          <Pressable onPress={() => { go('open'); setLooking(opensAt(seen)); }} accessibilityRole="button" accessibilityLabel={`Review my last quiz: ${seen.right} of ${seen.of} correct`}
            style={{ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 14, marginTop: 8, justifyContent: 'center', backgroundColor: c.panel, borderWidth: 1.5, borderColor: c.line }}>
            <Text style={{ color: c.accent, fontSize: 15, fontWeight: '800' }}>Review my last quiz: {seen.right} of {seen.of} ›</Text>
          </Pressable>
        )}
        {offered && !hard && !retrying && at === 0 && !answered && (
          <Pressable onPress={() => { go('dive'); again(true); }} accessibilityRole="button" accessibilityLabel={`Deep dive quiz${challenges.best[lesson] ? `: best ${challenges.best[lesson].right} of ${challenges.best[lesson].of}` : ''}. Harder questions, double points`}
            style={{ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 14, marginTop: 8, justifyContent: 'center', backgroundColor: c.pop }}>
            <Text style={{ color: c.onPop, fontSize: 15, fontWeight: '800' }}>Deep dive quiz{challenges.best[lesson] ? `: best ${challenges.best[lesson].right} of ${challenges.best[lesson].of}` : ', double points'} ›</Text>
          </Pressable>
        )}
        {hard && !retrying && at === 0 && !answered && (
          <Pressable onPress={() => { go('close'); again(false); }} accessibilityRole="button" style={{ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 14, marginTop: 8, justifyContent: 'center', backgroundColor: c.panel, borderWidth: 1.5, borderColor: c.line }}>
            <Text style={{ color: c.accent, fontSize: 15, fontWeight: '800' }}>‹ Back to the lesson quiz</Text>
          </Pressable>
        )}
        {/* how far the quiz is: it fills with every answer that is checked */}
        <View accessible accessibilityRole="progressbar" accessibilityLabel={`Quiz progress: ${done} of ${total} answered`} accessibilityValue={{ min: 0, max: total, now: done }} style={{ marginTop: 8, marginBottom: 2 }}>
          <Bar value={done / total} c={c} height={8} back={c.line} />
        </View>
          </>}
          question={question} picked={picked} chosen={chosen} onChosen={setChosen} reveal={retrying} explain={explained(question)} c={c} />
        <View style={{ marginTop: 12 }}>
          {answered && (
            <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
              <Mascot pose={correct ? 'idea' : 'oops'} size={80} />
              <Text accessibilityLiveRegion="polite" style={{ flex: 1, color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: '800' }}>
                {correct ? `✓ ${retrying ? 'Correct this time.' : 'Correct.'}${retrying ? '' : earned[at] ? ` +${earned[at]} points` : ''}` : `✕ Not quite. ${retrying ? 'The right answer is marked, with the reason.' : 'You can try this one again at the end.'}`}
              </Text>
            </View>
          )}
          {!answered && chosen === null && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{way.easy ? 'Tap an answer. You can still change it.' : 'Choose an answer. You can change it until you tap Check.'}</Text>}
        </View>
      </>
    );
  }
  return (
    <View style={{ flex: 1 }}>
      <Shift shift={shift}><ScrollView ref={scroller} style={{ flex: 1 }} contentContainerStyle={{ paddingHorizontal: 16, paddingTop: 14, paddingBottom: 16 }}>{body}</ScrollView></Shift>
      {foot && <View style={{ paddingHorizontal: 16, paddingBottom: 10, borderTopWidth: 1, borderColor: c.line }}>{foot}</View>}
    </View>
  );
}
