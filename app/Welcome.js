// The welcome. Professor Pico asks for a name and for the stage of life the learner is in, which everybody
// answers. A child then gives an age. A grown-up says what they know already, which is left out of their
// lessons, and how much they know about AI, in five levels. Then come a few questions, and he writes the
// answers on his pad. Together they choose the first lesson. It can be opened again from the settings.
import { useEffect, useMemo, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, TextInput, View, useWindowDimensions } from 'react-native';
import { LONGEST, TITLES, calledOf, tidy, withName } from './core/names';
import { CHILD, LEVELS, TEST, carry, isEasy, isSmall, keyFor, nameOf, number, placement, spoken, startAt, testLessons } from './classes';
import { KNOWN, STAGES, gradeFor, isGrown, needless, stageOf } from './classes/stages';
import { canSpeak, hush, say } from './narrator';
import { Avatar, AvatarChoice } from './Avatar';
import { VoiceChoice } from './VoiceChoice';
import { Mascot } from './Mascot';
import { Rise } from './Motion';
import { Prop } from './Prop';
import { Question } from './Practice';
import { buildTest } from './practice';
import { LESSONS, wayFor } from './path';
import { sound } from './sounds';
import { useStored } from './store';
import { useTheme } from './ui';
import { canTurn } from './useTurn';

const FACES = ['😶', '🙂', '🙂', '🙂', '😀', '😀', '😀', '😎', '😎', '🤓', '🤓'];

function Big({ title, onPress, quiet }) {
  const { c } = useTheme();
  return (
    <Pressable onPress={onPress} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 54, borderRadius: 27, paddingHorizontal: 22, alignItems: 'center', justifyContent: 'center', marginTop: 12, backgroundColor: quiet ? '#ffffff22' : c.pop, transform: [{ scale: pressed ? 0.97 : 1 }] })}>
      <Text style={{ color: quiet ? '#ffffff' : c.onPop, fontSize: 17, lineHeight: 22, fontWeight: '800', textAlign: 'center' }}>{title}</Text>
    </Pressable>
  );
}

// A small phone, upright or on its side, with a scene and its words.
function Phone({ wide, c }) {
  const long = 96, short = 50;
  return (
    <View style={{ width: wide ? long : short, height: wide ? short : long, borderRadius: 9, borderWidth: 4, borderColor: '#24356b', backgroundColor: '#dff1ef', alignItems: 'center', justifyContent: 'center' }}>
      <Mascot pose="wave" size={wide ? 34 : 24} />
      <View style={{ position: 'absolute', bottom: 4, width: wide ? 54 : 32, height: 5, borderRadius: 3, backgroundColor: c.pop }} />
    </View>
  );
}

// One of several answers. With `tick` (true or false) it is one that is switched on and off.
function Choice({ title, about, on, tick, onPress }) {
  const { c } = useTheme(), NIGHT = c.heroInk, box = tick !== undefined;
  return (
    <Pressable onPress={onPress} accessibilityRole={box ? 'checkbox' : 'button'} accessibilityState={box ? { checked: tick } : undefined} accessibilityLabel={`${title}. ${about}`}
      style={({ pressed }) => ({ minHeight: 62, borderRadius: 16, paddingHorizontal: 16, paddingVertical: 9, flexDirection: 'row', alignItems: 'center', gap: 12, backgroundColor: on || tick ? c.pop : '#ffffff', transform: [{ scale: pressed ? 0.97 : 1 }] })}>
      {box && <View style={{ width: 26, height: 26, borderRadius: 7, borderWidth: 2.5, borderColor: NIGHT, alignItems: 'center', justifyContent: 'center', backgroundColor: '#ffffff' }}><Text style={{ color: NIGHT, fontSize: 17, lineHeight: 21, fontWeight: '800' }}>{tick ? '✓' : ''}</Text></View>}
      <View style={{ flex: 1 }}>
        <Text style={{ color: on || tick ? c.onPop : NIGHT, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{title}</Text>
        <Text style={{ color: on || tick ? c.onPop : '#4d4d5c', fontSize: 14, lineHeight: 19 }}>{about}</Text>
      </View>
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

export function Welcome({ width, height, bottom, onDone, onClose, again, nameOnly }) {
  const { c, light: LIGHT } = useTheme(), NIGHT = c.heroInk;
  const [learner, change] = useStored('learner'), [settings, setSettings] = useStored('settings');
  const [step, setStep] = useState(nameOnly || (!again && !learner.asked) ? 'name' : !again && canTurn && !learner.turned ? 'screen' : !again && canSpeak && !learner.voiced ? 'voice' : 'stage'), [name, setName] = useState(learner.name), [title, setTitle] = useState(learner.title), [level, setLevel] = useState(null), [, addProgress] = useStored('progress'), [, addJourney] = useStored('journey'), [grade, setGrade] = useState(null), [rating, setRating] = useState(null);
  // Somebody who used the app before the stage was asked is asked for that alone, and keeps their level.
  const catching = !again && learner.level !== null && !stageOf(learner);
  const [stage, setStage] = useState(null), [knows, setKnows] = useState(stageOf(learner) && isGrown(learner.stage) ? learner.knows : KNOWN.filter((k) => k.usual).map((k) => k.key)), stageNow = STAGES.find((x) => x.key === stage);
  const [at, setAt] = useState(0), [answers, setAnswers] = useState([]), scroller = useRef(null);
  const child = isEasy(grade), way = useMemo(() => wayFor({ grade, part: 0, knows }), [grade, knows]);
  const round = useMemo(() => (step !== 'test' ? [] : buildTest(testLessons(rating, way.lessons).map((l) => way.key(l.key)), TEST(grade), number(grade) >= 0 ? keyFor('school', grade) : null, undefined, way.known)), [step === 'test', grade, rating]); // what they know does not change during the test
  const [result, setResult] = useState(null), [picking, setPicking] = useState(false), [choice, setChoice] = useState(null);

  const called = step === 'name' ? '' : calledOf({ name, title }), hi = (text) => withName(text, called);
  const ask = {
    name: nameOnly ? 'What should I call you?' : 'Hello! I am Professor Pico. What should I call you?',
    screen: `How do you like to hold the phone? You can change it at any time in the settings.`,
    voice: settings.sound ? `This is how I sound. Which voice do you like, and how fast shall I speak? You can change both at any time in the settings.` : 'I will be quiet. How fast shall the lessons go? You can change it, and turn my voice on, at any time in the settings.',
    stage: catching ? hi('One new question, so that the lessons fit you better.') : again ? hi('Who is learning?') : called ? `Nice to meet you, ${called}! Who is learning?` : 'Nice to meet you! Who is learning?',
    age: 'How old is the learner?',
    knows: 'What do you know well already? I leave out the lessons you do not need.',
    level: again ? hi('How much do you know now?') : 'And how much do you know about AI already?',
    ready: 'Shall I ask you a few questions? Then I know where you can begin.',
    rate: child ? 'How much do you know about robots that learn?' : 'How much do you know already, about AI and the maths you have at school?',
    test: at === 0 ? 'Now a small test, just to see. It is fine not to know!' : 'And the next one.',
    done: `${hi('I have noted it all.')} Here is where you begin.`,
  }[step];
  // He asks aloud too. During the test the question itself is read to the younger ones.
  useEffect(() => {
    if (settings.sound && step !== 'test') say(spoken(ask), settings);
    return hush;
  }, [step]);
  const turned = useRef(step);
  useEffect(() => { if (turned.current !== step) { turned.current = step; sound(step === 'done' ? 'reward' : 'next'); } }, [step]);
  useEffect(() => { if (scroller.current) scroller.current.scrollTo({ y: 0, animated: false }); }, [step, at]);

  const chosen = LEVELS.find((l) => l.key === level);
  const lines = [step !== 'name' && called, stageNow && stageNow.name, chosen ? chosen.name : number(grade) > 0 && nameOf(grade), !chosen && rating !== null && `Knows ${rating} out of 10`, result && `Test: ${result.right} of ${result.of} right`].filter(Boolean);
  const save = (next) => {
    addProgress((p) => ({ ...p, ...carry(p, learner.grade || 'none', next.grade) }));
    addJourney((j) => ({ ...j, heard: { ...j.heard, ...carry(j.heard, learner.grade || 'none', next.grade) } }));
    change({ stage, knows: isGrown(stage) ? knows : [], ...next });
  };
  const afterVoice = () => { hush(); if (learner.level !== null && stageOf(learner)) onDone(null); else setStep('stage'); };
  const chooseStage = (x) => {
    setStage(x.key); sound('pick');
    if (x.grown) setStep('knows'); else if (x.ages.length === 1) { setGrade(gradeFor(x.ages[0])); setStep('rate'); } else setStep('age');
  };
  // Someone who was only asked for the stage goes straight back to the lessons.
  const afterKnows = () => { if (catching) { hush(); change({ stage, knows }); onDone(null); } else setStep('level'); };
  const afterScreen = () => { if (canSpeak && !learner.voiced) setStep('voice'); else afterVoice(); };
  const giveName = (given) => {
    const next = given ? { name: tidy(name), title: tidy(name) ? title : '', asked: true } : { name: '', title: '', asked: true };
    setName(next.name); setTitle(next.title); change(next);
    // someone who already chose a level is asked for nothing else
    if (nameOnly) onDone(null); else if (canTurn && !learner.turned) setStep('screen'); else afterScreen();
  };
  const choose = (l) => {
    setLevel(l.key); setGrade(l.set); setRating(l.rating);
    if (l.rating > 0) { setStep('ready'); return; }
    save({ grade: l.set, level: l.key, rating: 0, part: 0, test: null }); setStep('done');
  };
  const back = () => {
    if (step === 'name' || (step === 'stage' && again)) onClose();
    else if (step === 'stage') setStep(canSpeak ? 'voice' : canTurn ? 'screen' : 'name');
    else if (step === 'voice') setStep(canTurn ? 'screen' : 'name');
    else if (step === 'screen') setStep('name');
    else if (step === 'age' || step === 'knows') { setStage(null); setStep('stage'); }
    else if (step === 'level') setStep('knows');
    else if (step === 'rate') { setRating(null); setGrade(null); if (stageNow.ages.length > 1) setStep('age'); else { setStage(null); setStep('stage'); } }
    else { setLevel(null); setRating(null); setGrade(null); setStep('level'); }
  };
  const finish = (part, test) => { setResult(test ? { ...test, part } : null); save({ grade, level: chosen ? chosen.key : CHILD, rating: rating === null ? 0 : rating, part, test }); };
  const next = () => {
    setChoice(null);
    if (at < round.length - 1) { setAt(at + 1); return; }
    const right = round.filter((x, i) => x.options[answers[i]].right).length;
    finish(placement(rating, right, round.length), { right, of: round.length });
    setStep('done');
  };
  const skip = () => { finish(0, null); setStep('done'); };
  const part = result ? result.part : 0, first = way.lessons[startAt(part, way.lessons)], window = useWindowDimensions(), beside = window.width > window.height && window.height < 700; // on its side, he stands next to his questions
  const across = beside ? Math.min(window.width - 32, 900) : Math.min(width, 520), column = beside ? Math.floor(across * 0.56) : across, tile = Math.floor((column - 32 - 3 * 8) / 4);

  return (
    <View style={{ flex: 1, backgroundColor: c.hero }}>
      <ScrollView ref={scroller} keyboardShouldPersistTaps="handled" contentContainerStyle={{ width: across, alignSelf: 'center', paddingHorizontal: beside ? 0 : 16, paddingTop: beside ? 6 : 12, paddingBottom: bottom + 24, ...(beside ? { flexDirection: 'row', gap: 16 } : {}) }}>
        <View style={beside ? { flex: 1 } : null}>
        <View style={{ minHeight: 44, flexDirection: 'row', justifyContent: 'space-between' }}>
          {step === 'rate' || step === 'ready' || step === 'age' || step === 'knows' || (step === 'stage' && !catching) || (step === 'name' && onClose) || step === 'level' || step === 'voice' || step === 'screen' ? <Pressable onPress={back} accessibilityRole="button" style={{ minHeight: 44, minWidth: 60, justifyContent: 'center' }}><Text style={{ color: '#ffffff', fontSize: 17, fontWeight: '700' }}>‹ Back</Text></Pressable> : <View />}
        </View>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          <Mascot key={step} pose={step === 'name' ? 'wave' : step === 'voice' ? 'close' : ['stage', 'age', 'level'].includes(step) ? 'point' : step === 'done' ? 'cap' : 'note'} size={step === 'test' ? 96 : beside ? 120 : Math.min(150, height * 0.2)} />
          <View style={{ flex: 1, gap: 8 }}>
            <View style={{ backgroundColor: '#ffffff', borderRadius: 18, paddingHorizontal: 14, paddingVertical: 11 }}><Text accessibilityRole="header" accessibilityLiveRegion="polite" style={{ color: NIGHT, fontSize: 18, lineHeight: 24, fontWeight: '800' }}>{ask}</Text></View>
            {step !== 'test' && <Notes lines={lines} />}
          </View>
        </View>

        </View>
        <View style={beside ? { width: column } : null}>
        {step === 'name' && (
          <Rise when style={{ marginTop: 18 }}>
            <TextInput value={name} onChangeText={setName} accessibilityLabel="Your name" placeholder="Your name" placeholderTextColor="#66666f" maxLength={LONGEST} autoCapitalize="words" autoCorrect={false} autoComplete="off" returnKeyType="done"
              onSubmitEditing={() => { if (tidy(name)) giveName(true); }} style={{ minHeight: 58, borderRadius: 16, backgroundColor: '#ffffff', color: NIGHT, fontSize: 21, fontWeight: '700', paddingHorizontal: 16 }} />
            <Text style={{ color: '#ffffff', fontSize: 15, lineHeight: 21, marginTop: 14 }}>A title, if you like. Tap it again to go without.</Text>
            {Object.entries(TITLES).map(([who, titles]) => (
              <View key={who} style={{ marginTop: 10 }}>
                <Text style={{ color: '#ffffff', fontSize: 15, fontWeight: '800' }}>{who}</Text>
                <View accessibilityRole="radiogroup" accessibilityLabel={`Titles ${who.toLowerCase()}`} style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 6 }}>
                  {titles.map((t) => {
                    const on = title === t;
                    return (
                      <Pressable key={t} onPress={() => { sound('pick'); setTitle(on ? '' : t); }} role="radio" aria-checked={on} style={{ minWidth: 56, minHeight: 46, borderRadius: 23, paddingHorizontal: 14, alignItems: 'center', justifyContent: 'center', backgroundColor: on ? c.pop : '#ffffff' }}>
                        <Text style={{ color: on ? c.onPop : NIGHT, fontSize: 16, fontWeight: '800' }}>{t}</Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>
            ))}
            <Pressable onPress={() => setPicking(!picking)} accessibilityRole="button" aria-expanded={picking} style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 60, marginTop: 14 }}>
              <Avatar learner={{ ...learner, name: tidy(name) }} size={52} />
              <Text style={{ flex: 1, color: '#ffffff', fontSize: 16, fontWeight: '700' }}>{learner.photo ? 'Change the picture' : 'Add a picture, if you like'}</Text>
              <Text style={{ color: '#ffffff', fontSize: 20 }}>{picking ? '–' : '+'}</Text>
            </Pressable>
            {picking && <View style={{ backgroundColor: LIGHT.page, borderRadius: 20, padding: 14, marginTop: 6 }}><AvatarChoice learner={learner} c={LIGHT} onChange={(photo) => change({ photo })} /></View>}
            {!!tidy(name) && <Big title={nameOnly ? `Call me ${calledOf({ name, title })}` : `I am ${calledOf({ name, title })}`} onPress={() => giveName(true)} />}
            <Pressable onPress={() => giveName(false)} accessibilityRole="button" style={{ minHeight: 48, justifyContent: 'center', alignItems: 'center', marginTop: 6 }}><Text style={{ color: '#ffffff', fontSize: 15, fontWeight: '700', textDecorationLine: 'underline' }}>Go on without a name</Text></Pressable>
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, textAlign: 'center' }}>Your name and picture stay on this device, unless you make a backup.</Text>
          </Rise>
        )}

        {step === 'screen' && (
          <Rise when style={{ marginTop: 18 }}>
            <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', gap: 10 }}>
              {[['tall', 'Portrait', 'Upright, easy to hold in one hand'], ['wide', 'Landscape', 'On its side, with the largest scenes']].map(([key, titled, about]) => {
                const on = (settings.screen || 'tall') === key;
                return (
                  <Pressable key={key} onPress={() => { sound('pick'); setSettings({ screen: key }); }} role="radio" aria-checked={on} aria-label={`${titled}. ${about}`}
                    style={{ flex: 1, borderRadius: 18, padding: 12, alignItems: 'center', backgroundColor: '#ffffff', borderWidth: 5, borderColor: on ? c.pop : '#ffffff' }}>
                    <View style={{ height: 104, justifyContent: 'center' }}><Phone wide={key === 'wide'} c={c} /></View>
                    <Text style={{ color: NIGHT, fontSize: 18, lineHeight: 24, fontWeight: '800' }}>{on ? '✓ ' : ''}{titled}</Text>
                    <Text style={{ color: '#4d4d5c', fontSize: 14, lineHeight: 19, textAlign: 'center' }}>{about}</Text>
                  </Pressable>
                );
              })}
            </View>
            <Big title={`Go on in ${settings.screen === 'wide' ? 'landscape' : 'portrait'}`} onPress={() => { if (!settings.screen) setSettings({ screen: 'tall' }); change({ turned: true }); afterScreen(); }} />
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, textAlign: 'center', marginTop: 10 }}>To change it later, tap Settings on the home screen and go to "Portrait or landscape".</Text>
          </Rise>
        )}

        {step === 'voice' && (
          <Rise when style={{ marginTop: 18 }}>
            <View style={{ backgroundColor: LIGHT.page, borderRadius: 20, paddingTop: 4, paddingBottom: 14 }}><VoiceChoice c={LIGHT} few={6} /></View>
            <Big title={settings.sound ? 'I like it this way' : 'Go on without a voice'} onPress={() => { change({ voiced: true }); afterVoice(); }} />
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, textAlign: 'center', marginTop: 10 }}>To change it later, tap Settings on the home screen and go to "Professor Pico's voice".</Text>
          </Rise>
        )}

        {step === 'level' && (
          <Rise when style={{ marginTop: 18, gap: 9 }}>
            {LEVELS.map((l) => (
              <Pressable key={l.key} onPress={() => choose(l)} accessibilityRole="button"
                style={({ pressed }) => ({ minHeight: 62, borderRadius: 16, paddingHorizontal: 16, paddingVertical: 9, justifyContent: 'center', backgroundColor: again && learner.level === l.key ? c.pop : '#ffffff', transform: [{ scale: pressed ? 0.97 : 1 }] })}>
                <Text style={{ color: NIGHT, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{l.name}</Text>
                <Text style={{ color: '#4d4d5c', fontSize: 14, lineHeight: 19 }}>{l.about}</Text>
              </Pressable>
            ))}
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, textAlign: 'center' }}>Your answers stay on this device, unless you make a backup.</Text>
          </Rise>
        )}

        {step === 'ready' && (
          <Rise when style={{ marginTop: 18 }}>
            <Big title={`Start the test: ${TEST(grade)} questions`} onPress={() => { hush(); setStep('test'); }} />
            <Big quiet title="No test. Start with the first lesson" onPress={skip} />
          </Rise>
        )}

        {step === 'stage' && (
          <Rise when style={{ marginTop: 18, gap: 9 }}>
            {STAGES.map((x) => <Choice key={x.key} title={x.name} about={x.about} on={again && stageOf(learner) === x.key} onPress={() => chooseStage(x)} />)}
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, textAlign: 'center' }}>Setting it up for somebody else? Choose for the one who will learn. Your answers stay on this device, unless you make a backup.</Text>
          </Rise>
        )}

        {step === 'age' && (
          <Rise when style={{ marginTop: 18 }}>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
              {stageNow.ages.map((age) => (
                <Pressable key={age} onPress={() => { setGrade(gradeFor(age)); setStep('rate'); }} accessibilityRole="button" accessibilityLabel={`${age} years old`}
                  style={({ pressed }) => ({ width: tile, height: 62, borderRadius: 16, alignItems: 'center', justifyContent: 'center', backgroundColor: '#ffffff', transform: [{ scale: pressed ? 0.94 : 1 }] })}>
                  <Text style={{ color: NIGHT, fontSize: 25, fontWeight: '800' }}>{age}</Text>
                </Pressable>
              ))}
            </View>
            <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 20, textAlign: 'center', marginTop: 12 }}>The words, the maths and the lessons are chosen for this age.</Text>
          </Rise>
        )}

        {step === 'knows' && (
          <Rise when style={{ marginTop: 18, gap: 9 }}>
            {KNOWN.map((k) => {
              const on = knows.includes(k.key);
              return <Choice key={k.key} title={k.name} about={k.about} tick={on} onPress={() => { sound('pick'); setKnows(on ? knows.filter((x) => x !== k.key) : [...knows, k.key]); }} />;
            })}
            <Text accessibilityLiveRegion="polite" style={{ color: '#ffffff', fontSize: 15, lineHeight: 21, textAlign: 'center' }}>
              {needless(knows).length ? `Left out: ${LESSONS.filter((l) => needless(knows).includes(l.key)).map((l) => l.name.replace(/\?$/, '')).join(', ')}. You find them on the page Extra.` : 'Nothing is left out: you get every lesson.'}
            </Text>
            <Big title="Go on" onPress={afterKnows} />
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
                    style={{ width: tile, height: 62, borderRadius: 16, flexDirection: 'row', gap: 5, alignItems: 'center', justifyContent: 'center', backgroundColor: on ? c.pop : '#ffffff' }}>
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
            <Question label={`Question ${at + 1} of ${round.length}`} grade={grade} question={round[at]} picked={answers[at]} chosen={choice} onChosen={setChoice} c={LIGHT} />
            {answers[at] === undefined && choice !== null && <Big title={`Check answer ${'ABCD'[choice]}`} onPress={() => setAnswers((list) => { if (list[at] !== undefined) return list; const copy = list.slice(); copy[at] = choice; return copy; })} />}
            {answers[at] !== undefined && <Big title={at === round.length - 1 ? 'See where I begin' : 'Next question'} onPress={next} />}
            {answers[at] === undefined && <Pressable onPress={skip} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', alignItems: 'center', marginTop: 8 }}><Text style={{ color: LIGHT.accent, fontSize: 15, fontWeight: '700' }}>Skip the test</Text></Pressable>}
          </Rise>
        )}

        {step === 'done' && (
          <Rise when style={{ marginTop: 18, backgroundColor: LIGHT.page, borderRadius: 20, padding: 16 }}>
            {result && <Text style={{ color: LIGHT.ink, fontSize: 18, lineHeight: 24, fontWeight: '800', marginBottom: 4 }}>{called ? `${called}, you got` : 'You got'} {result.right} of {result.of} right.</Text>}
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
        </View>
      </ScrollView>
    </View>
  );
}
