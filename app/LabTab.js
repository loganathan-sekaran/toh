// The Lab tab of a lesson: several small labs of different kinds, each done by hand and scored by
// itself. A lab is scored by its accuracy, the share that is right, and the best
// run of each stays. The labs are written in labs.js, and laid out and scored in core/labs.js.
import { useContext, useEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { Icon } from './Mascot';
import { HandsOn } from './HandsOn';
import { firstOrder } from './OrderLab';
import { Bar } from './Motion';
import { ReadPage, useReadAloud } from './ReadAloud';
import { listWords } from './core/pageWords';
import { Retake } from './Retake';
import { retakeOf } from './core/retake';
import { FirstTry } from './FirstTry';
import { Shift, useShift } from './Motion';
import { resultSound } from './core/transitions';
import { testingOn } from './core/edition';
import { dayName, worth } from './core/journey';
import { HANDS_ON, accuracy, better, hardOpen, isRight, labPassed, missed, missedCards, plan, pointsFor, sizeOf, verdict } from './core/labs';
import { starsOf, starsText } from './core/stars';
import { Stars } from './Stars';
import { LABS, labsOf } from './labs';
import { sound } from './sounds';
import { useStored } from './store';
import { useJourney } from './useJourney';
import { nextAfter } from './path';
import { OpenLesson } from './Shell';
import { useWay } from './useWay';
import { beginWith, cardsOf, draftOf, forget, keepCards } from './useWork';
import { Button, Heading } from './ui';

const KIND = { fix: 'Clean the table by hand', line: 'Move the line', tune: 'Set it by hand', pairs: 'Join the pairs', build: 'Build it from parts', teach: 'Label and teach', balance: 'Choose the mix', gate: 'Set the threshold', read: 'Read a graph', sort: 'Sort the cards', order: 'Put in order' };
const kindOf = (lab) => lab.kind;
// how much there is to it, in its own words
const sizeText = (lab) => (lab.kind === 'fix' ? `${lab.cards.length} rows` : lab.kind === 'line' ? `${lab.train.length} dots` : lab.kind === 'tune' ? '20 steps' : lab.kind === 'read' ? `${lab.asks.length} places` : lab.kind === 'gate' ? `${lab.yes.length + lab.no.length} scores` : lab.kind === 'pairs' ? `${lab.pairs.length} pairs` : lab.kind === 'build' ? `${lab.parts.length} parts` : lab.kind === 'teach' ? `${lab.items.length} sentences` : lab.kind === 'balance' ? `${lab.budget} examples` : `${sizeOf(lab)} ${lab.kind === 'order' ? 'steps' : 'cards'}`);

// What has to be known for a lab, and what its words mean, so that the result brings nothing new.
function Facts({ lab, c }) {
  if (!lab.facts) return null;
  return (
    <View style={{ borderRadius: 12, borderWidth: 1.5, borderColor: c.line, paddingHorizontal: 12, paddingVertical: 8, marginTop: 8 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 14, lineHeight: 20, fontWeight: '800' }}>Good to know</Text>
      {lab.facts.map((fact) => (
        <View key={fact} style={{ flexDirection: 'row', gap: 6 }}>
          <Text style={{ color: c.ink, fontSize: 14, lineHeight: 20 }}>•</Text>
          <Text style={{ flex: 1, color: c.ink, fontSize: 14, lineHeight: 20 }}>{fact}</Text>
        </View>
      ))}
    </View>
  );
}

// After its result a run leads on: `onNext` to the next lab that is still to do, `onward` to what comes after
// the labs when they are all done ({ title, go }), `onHard` to an advanced lab, and `onHome` back to the lessons.
function Run({ lab, number, count, c, best, onDone, onFirst, onLeave, onNext, onward, onHard, onHome, bottom }) {
  const hands = HANDS_ON.includes(lab.kind), { width } = useWindowDimensions(); // done by hand, and scored by what comes of it: see HandsOn.js
  // what was answered before is there again, when the lab was left in the middle
  const before = useRef(hands ? null : cardsOf(lab.id)).current;
  const [attempt, setAttempt] = useState(before ? before.attempt : 1), [only, setOnly] = useState(before && before.only ? before.only : null); // `only`: the cards that were missed, tried again
  const steps = hands ? [] : plan(lab, attempt).filter((n) => !only || only.includes(n));
  const resumed = !!before && before.at < steps.length && before.answers.length <= before.at + 1;
  const [at, setAt] = useState(resumed ? before.at : 0), [answers, setAnswers] = useState(resumed ? before.answers : []), [score, setScore] = useState(null), [paid, setPaid] = useState(0), [notes, setNotes] = useState([]), [said, setSaid] = useState(null);
  const item = steps[at], picked = answers[at], answered = !hands && picked !== undefined, good = answered && isRight(lab, item, picked);
  const [shift, go] = useShift(); // how the next card comes, and the result
  const show = (done) => { go('reveal'); sound(resultSound(done.right === done.of, labPassed(done))); setScore(done); setPaid(onDone(done)); };
  // a hands-on lab says itself how it went
  const [feat, setFeat] = useState(null); // all right in the very first run: how often that was so far, and in a row
  const finished = (done, rows = [], words = null) => { setFeat(onFirst(done.right === done.of)); setNotes(rows); setSaid(words); show(done); };
  const pick = (answer) => {
    if (answered) return;
    sound(isRight(lab, item, answer) ? 'right' : 'wrong');
    if (!isRight(lab, item, answer)) onFirst(false); // one miss settles how the very first run went
    setAnswers((list) => [...list, answer]);
  };
  const next = () => {
    if (at < steps.length - 1) { go('turn'); setAt(at + 1); return; }
    // what was right in the run before stays right when only the missed cards are tried again
    const left = missedCards(lab, steps, answers), done = { right: sizeOf(lab) - left.length, of: sizeOf(lab) };
    setFeat(onFirst(done.right === done.of));
    setNotes(missed(lab, steps, answers)); show(done);
  };
  useEffect(() => { if (!hands && !score && answers.length > 0) keepCards(lab.id, { attempt, at, answers, ...(only ? { only } : {}) }); }, [attempt, at, answers]);
  // The result of joined pairs, of a graph that was read and of cards ends that run. Other work stays, to be gone on with.
  const lasting = hands && !['pairs', 'read'].includes(lab.kind);
  useEffect(() => { if (score && !lasting) forget(lab.id); }, [score]);
  const back = () => { go('retry'); setScore(null); setNotes([]); setSaid(null); };
  // Only what was missed, once more: the missed cards, or the pairs that were not joined at once.
  const missedNow = notes.filter((note) => !note.ok).map((note) => note.row), retry = !lasting && lab.kind !== 'read' && missedNow.length > 0;
  const redo = () => {
    if (hands) beginWith(lab.id, { joined: lab.pairs.map((_, k) => k).filter((k) => !missedNow.includes(k)), misses: [], again: missedNow.length }); else setOnly(missedNow);
    setAttempt(attempt + 1); setAt(0); setAnswers([]); back(); // which brings the lab in again
  };
  const again = () => { go('retry'); forget(lab.id); setOnly(null); setAttempt(attempt + 1); setAt(0); setAnswers([]); setScore(null); setNotes([]); setSaid(null); };
  // What is read aloud: the task and what is shown, with the choices by their letters, and after the
  // answer whether it was right, and why.
  const LETTERS = 'ABCDEFGH', orderNow = () => ((draftOf(lab.id) || {}).now || firstOrder(lab)).order;
  // Pairs that come back are counted in the work itself, so that it is still said after leaving the lab.
  const returned = hands ? ((draftOf(lab.id) || {}).now || {}).again : 0, retake = only ? retakeOf('card') : returned > 0 ? retakeOf('pairs', { many: returned }) : null;
  const words = () => {
    if (score) return `Accuracy ${accuracy(score)} percent. ${verdict(score)}${said ? ` ${said}` : ''}`;
    const task = [...(retake ? [retake.title] : []), lab.ask, ...(at === 0 && lab.facts ? lab.facts : [])].join(' '); // what is good to know once, with the first card
    if (lab.kind === 'order') return `${task} ${orderNow().map((n, k) => `${k + 1}: ${lab.steps[n]}.`).join(' ')}`; // the steps as they lie now
    if (hands) return task;
    if (answered) return `${good ? 'Right.' : `Not quite. It belongs in: ${lab.bins[lab.cards[item].bin]}.`} ${lab.cards[item].why}`;
    const shown = `${lab.cards[item].text.replace(/"/g, '')}${/[.?!]"?$/.test(lab.cards[item].text) ? '' : '.'}`;
    return `${task} ${shown} ${lab.bins.map((name, k) => `${LETTERS[k]}: ${name}.`).join(' ')}`.replace(/\s+/g, ' ');
  };
  const { buttons } = useReadAloud({ text: words, when: [lab.id, attempt, at, answered, !!score], c, wait: answered ? 500 : 0, hint: hands ? (lab.kind === 'order' ? 'Reads the task and its steps' : 'Reads the task') : 'Reads the task and its choices' });
  const top = (
    <View style={{ paddingHorizontal: 16, paddingTop: 8 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <Text numberOfLines={2} style={{ flex: 1, color: c.soft, fontSize: 14, lineHeight: 18, fontWeight: '700' }}>{lab.hard ? 'Advanced lab' : `Lab ${number} of ${count}`}: {lab.title}</Text>
        {!!score && buttons}
        <Pressable onPress={onLeave} accessibilityRole="button" accessibilityLabel="Back to the labs of this lesson" style={{ minHeight: 40, justifyContent: 'center', paddingLeft: 8 }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>All labs</Text></Pressable>
      </View>
    </View>
  );
  if (score) {
    const percent = accuracy(score), kept = better(best, score);
    return (
      <View style={{ flex: 1 }}>
        {top}
        <Shift shift={shift}><ScrollView style={{ flex: 1 }} contentContainerStyle={{ padding: 16, alignItems: 'center' }}>
          <Stars count={starsOf(score)} size={52} />
          <View accessible accessibilityLabel={`Accuracy: ${percent} percent. ${score.right} of ${score.of} right`} style={{ alignItems: 'center' }}>
            <Text style={{ color: labPassed(score) ? c.best : c.ink, fontSize: 64, lineHeight: 72, fontWeight: '800' }}>{percent}%</Text>
            <Text style={{ color: c.soft, fontSize: 16, fontWeight: '700' }}>Accuracy  ·  {score.right} of {score.of} right</Text>
          </View>
          <Text style={{ color: c.ink, fontSize: 17, lineHeight: 24, fontWeight: '700', textAlign: 'center', marginTop: 12 }}>{verdict(score)}</Text>
          {paid > 0 && <Text style={{ color: c.best, fontSize: 20, fontWeight: '800', marginTop: 6 }}>+{paid} points</Text>}
          {score.right < score.of && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, textAlign: 'center', marginTop: 6 }}>{retry ? 'Try what you missed again now' : 'Run it again now and put it right'}: you can still get full marks.</Text>}
          {!!feat && <FirstTry feat={feat} c={c} />}
          {/* what came of it, worked out from what was done */}
          {!!said && <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, textAlign: 'center', marginTop: 10 }}>{said}</Text>}
          {notes.length > 0 && (
            <View style={{ alignSelf: 'stretch', gap: 6, marginTop: 12 }}>
              {!hands && <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: '800' }}>What you missed</Text>}
              {notes.map((note) => <Text key={note.row} style={{ color: c.ink, fontSize: 15, lineHeight: 21 }}><Text style={{ color: note.ok ? c.best : c.circles, fontWeight: '800' }}>{note.ok ? '✓' : '✕'} </Text>{note.text}</Text>)}
            </View>
          )}
          {!!lab.why && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, textAlign: 'center', marginTop: 10 }}>{lab.why}</Text>}
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, textAlign: 'center', marginTop: 10 }}>Your best run of this lab: {accuracy(kept)}%. {labPassed(kept) ? 'It is passed.' : 'A lab is passed with two stars: more than two thirds right.'}</Text>
        </ScrollView></Shift>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 10, paddingHorizontal: 16, paddingTop: 8, paddingBottom: bottom + 8, borderTopWidth: 1, borderColor: c.line }}>
          {/* what was done by hand is still there, to be made better: "Start over" beside it begins afresh */}
          {retry && <View style={{ flexBasis: '100%' }}><Button c={c} main title={missedNow.length === 1 ? 'Try the missed one again' : `Try the ${missedNow.length} missed ones again`} onPress={redo} /></View>}
          <Button c={c} grow title="Run this lab again" onPress={lasting ? back : again} />
          {/* on to the next lab that is open, or back to the list */}
          {!!onHard && <Button c={c} grow title="Advanced lab ›" onPress={onHard} />}
          {!!onward && !!onHome && <Button c={c} grow title="Back to the lessons" onPress={onHome} />}
          <Button c={c} main={!retry} grow title={onNext ? 'Next lab ›' : onward ? onward.title : 'All labs ›'} onPress={onNext || (onward ? onward.go : onLeave)} />
        </View>
      </View>
    );
  }
  if (hands) {
    return (
      <View style={{ flex: 1 }}>
        {top}
        <Shift shift={shift}><ScrollView style={{ flex: 1 }} keyboardShouldPersistTaps="handled" contentContainerStyle={{ paddingHorizontal: 16, paddingBottom: bottom + 16 }}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
            {/* the task in a few lines, so that what is done by hand has the room */}
            <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: '700' }}>{lab.ask}</Text>
            {buttons}
          </View>
          <Facts lab={lab} c={c} />
          <HandsOn key={attempt} lab={lab} c={c} width={Math.min(width, 720)} onDone={finished} seed={attempt} />
        </ScrollView></Shift>
      </View>
    );
  }
  // a choice with a long word gets a line of its own: two of them do not fit next to each other on a phone
  const roomy = lab.bins.some((name) => name.split(' ').some((word) => word.length > 10));
  return (
    <View style={{ flex: 1 }}>
      {top}
      <View style={{ paddingHorizontal: 16, paddingBottom: 6 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 4 }}>
          <Text style={{ flex: 1, color: c.soft, fontSize: 14, fontWeight: '700' }}>{only ? 'Another try: card' : 'Card'} {at + 1} of {steps.length}</Text>
          {buttons}
        </View>
        <Bar value={(at + (answered ? 1 : 0)) / steps.length} c={c} height={8} back={c.line} />
      </View>
      <Shift shift={shift}><ScrollView style={{ flex: 1 }} contentContainerStyle={{ paddingHorizontal: 16, paddingBottom: 12 }}>
        {retake && <Retake words={retake} c={c} />}
        <Heading c={c}>{lab.ask}</Heading>
        {!answered && <Facts lab={lab} c={c} />}
        <View style={{ borderRadius: 16, backgroundColor: c.panel, padding: 16, marginTop: 10, minHeight: 86, justifyContent: 'center' }}>
          <Text accessibilityRole="text" style={{ color: c.ink, fontSize: 19, lineHeight: 26, fontWeight: '800', textAlign: 'center' }}>{lab.cards[item].text}</Text>
        </View>
        <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
          {lab.bins.map((name, k) => {
            const mine = picked === k, right = answered && isRight(lab, item, k), letter = LETTERS[k];
            return (
              <Pressable key={k} onPress={() => pick(k)} disabled={answered} accessibilityRole="radio" accessibilityState={{ checked: mine, disabled: answered }} accessibilityLabel={`${letter}: ${name}${right ? ', right' : answered && mine ? ', not right' : ''}`}
                style={{ flexGrow: 1, flexBasis: roomy ? '100%' : '45%', minHeight: 52, borderRadius: 14, borderWidth: 2, paddingHorizontal: 10, paddingVertical: 8, flexDirection: 'row', alignItems: 'center', gap: 8, borderColor: right ? c.best : answered && mine ? c.circles : c.line, backgroundColor: right || mine ? c.panel : 'transparent' }}>
                {/* its letter, as on the answers of a quiz */}
                <View style={{ width: 26, height: 26, borderRadius: 13, borderWidth: 1.5, borderColor: c.ink, alignItems: 'center', justifyContent: 'center' }}><Text style={{ color: c.ink, fontSize: 13, fontWeight: '800' }}>{letter}</Text></View>
                <Text style={{ flex: 1, color: c.ink, fontSize: 16, lineHeight: 21, fontWeight: '700' }}>{right ? '✓ ' : answered && mine ? '✕ ' : ''}{name}</Text>
              </Pressable>
            );
          })}
        </View>
        {answered && (
          <View accessibilityLiveRegion="polite" style={{ borderRadius: 14, backgroundColor: c.panel, padding: 12, marginTop: 12 }}>
            <Text style={{ color: good ? c.best : c.ink, fontSize: 16, fontWeight: '800' }}>{good ? '✓ Right.' : `✕ Not quite. It belongs in: ${lab.bins[lab.cards[item].bin]}`}</Text>
            <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, marginTop: 4 }}>{lab.cards[item].why}</Text>
          </View>
        )}
      </ScrollView></Shift>
      <View style={{ paddingHorizontal: 16, paddingTop: 8, paddingBottom: bottom + 8, borderTopWidth: 1, borderColor: c.line }}>
        <Button c={c} main disabled={!answered} title={at < steps.length - 1 ? 'Next ›' : 'See my accuracy'} onPress={next} />
      </View>
    </View>
  );
}

export function LabTab({ lesson, c, bottom = 0, onBack }) {
  const labs = labsOf(lesson), about = LABS[lesson], [open, setOpened] = useState(null);
  // into a lab, on to the next one, and back to the list
  const [shift, go] = useShift(), setOpen = (k) => { go(k === null ? 'close' : open === null ? 'dive' : 'forward'); setOpened(k); };
  const openLesson = useContext(OpenLesson), way = useWay(), [progress] = useStored('progress');
  // The tab itself opens when the quiz is done (see core/flow.js). Here, the advanced labs wait for the regular ones.
  const [kept, change] = useStored('labs'), trip = useJourney();
  // A finished run: the better run stays, and it pays a few points for each right
  // decision, once a day. Put right on the same day, it pays what was missing.
  const done = (id, hard) => (score) => {
    change((all) => ({ ...all, best: { ...all.best, [id]: better(all.best[id], score) } }));
    const once = `lab ${id}`, full = pointsFor(score, hard), pays = worth(trip.journey, full, dayName(new Date()), once);
    trip.learned(full, once);
    return pays;
  };
  const [settings] = useStored('settings');
  const leap = hardOpen(kept.best, labs) || testingOn(settings), shut = (lab) => lab.hard && !leap; // in testing mode everything is open
  if (open !== null) {
    // What comes after this lab: the next regular lab that is still to pass. When they are all passed, the
    // way leads on from here, to the next lesson or back to the lessons, and an advanced lab is offered.
    const todo = (hard) => { const order = [...labs.keys()].filter((k) => k !== open && !!labs[k].hard === hard && !shut(labs[k]) && !labPassed(kept.best[labs[k].id])); return order.find((k) => k > open) ?? order[0]; };
    const next = todo(false), allDone = labs.filter((lab) => !lab.hard).every((lab) => labPassed(kept.best[lab.id])), extra = allDone ? todo(true) : undefined;
    const following = allDone && openLesson ? nextAfter(way, lesson, progress) : null;
    const onward = !allDone ? null : following ? { title: `Next lesson: ${following.name} ›`, go: () => openLesson(following.key) } : onBack ? { title: 'Back to the lessons ›', go: onBack } : null;
    return <Shift shift={shift}><Run key={open} lab={labs[open]} number={open + 1} count={labs.length} c={c} best={kept.best[labs[open].id]} bottom={bottom} onDone={done(labs[open].id, labs[open].hard)} onLeave={() => setOpen(null)}
      onFirst={(perfect) => trip.firstRun(`lab ${labs[open].id}`, perfect, !!kept.best[labs[open].id])}
      onNext={next !== undefined ? () => setOpen(next) : null} onward={onward} onHard={extra !== undefined ? () => setOpen(extra) : null} onHome={following ? onBack : null} /></Shift>;
  }
  const passed = labs.filter((lab) => labPassed(kept.best[lab.id])).length, WHY = 'Opens when the regular labs of this lesson are passed';
  const intro = `${about.intro} Each lab is scored by its accuracy and earns stars of its own. Two stars in one of them are needed to go on. ${passed} of ${labs.length} passed.`;
  const standOf = (lab) => { const best = kept.best[lab.id]; return shut(lab) ? WHY : best ? `Best accuracy ${accuracy(best)}%` : draftOf(lab.id) ? 'Begun: go on where you were' : 'Not tried yet'; };
  return (
    <Shift shift={shift}><ScrollView style={{ flex: 1 }} contentContainerStyle={{ padding: 16, paddingBottom: bottom + 16 }}>
      <ReadPage c={c} grade={way.grade} when={['labs']} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => listWords(about.title, intro, labs.map((lab, k) => ({ name: `${lab.hard ? 'Advanced lab' : `Lab ${k + 1}`}: ${lab.title}`, note: standOf(lab) })))}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Icon name="lab" size={40} /><View style={{ flex: 1 }}><Heading c={c}>{about.title}</Heading></View></View>
      </ReadPage>
      <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 4 }}>{intro}</Text>
      {labs.map((lab, k) => {
        const best = kept.best[lab.id], ok = labPassed(best), locked = shut(lab), why = WHY;
        return (
          <Pressable key={lab.id} onPress={() => setOpen(k)} disabled={locked} accessibilityRole="button" accessibilityState={{ disabled: locked }} accessibilityLabel={`${lab.hard ? 'Advanced lab' : `Lab ${k + 1}`}: ${lab.title}. ${KIND[kindOf(lab)]}, ${sizeText(lab)}${lab.hard ? ', double points' : ''}. ${locked ? `Locked. ${why}` : best ? `Best accuracy ${accuracy(best)} percent, ${starsText(starsOf(best))}${ok ? ', passed' : ''}` : draftOf(lab.id) ? 'Begun: go on where you were' : 'Not tried yet'}`}
            style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 16, borderWidth: 2, borderColor: ok ? c.best : lab.hard ? c.pop : c.line, backgroundColor: c.panel, padding: 12, marginTop: 10, opacity: locked ? 0.55 : pressed ? 0.85 : 1 })}>
            <View style={{ width: 44, height: 44, borderRadius: 22, alignItems: 'center', justifyContent: 'center', backgroundColor: ok ? c.best : lab.hard ? c.pop : c.accent }}>{locked ? <Icon name="lock" size={26} /> : lab.hard && !ok ? <Icon name="challenge" size={28} /> : <Text style={{ color: '#ffffff', fontSize: 19, fontWeight: '800' }}>{ok ? '✓' : k + 1}</Text>}</View>
            <View style={{ flex: 1 }}>
              <Text style={{ color: c.soft, fontSize: 13, fontWeight: '700' }}>{lab.hard ? 'Advanced  ·  double points  ·  ' : ''}{KIND[kindOf(lab)]}  ·  {sizeText(lab)}</Text>
              <Text style={{ color: c.ink, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{lab.title}</Text>
              <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6, marginTop: 2 }}>
                {!!best && <View style={{ flexDirection: 'row' }}>{[1, 2, 3].map((n) => <Icon key={n} name={n <= starsOf(best) ? 'star' : 'starOff'} size={18} />)}</View>}
                <Text style={{ color: best ? c.ink : c.soft, fontSize: 14, fontWeight: '700', flexShrink: 1 }}>{standOf(lab)}</Text>
              </View>
            </View>
            <Text style={{ color: c.ink, fontSize: 26, fontWeight: '800' }}>›</Text>
          </Pressable>
        );
      })}
    </ScrollView></Shift>
  );
}
