// The frame every lesson sits in. The home screen is in Home.js.
//
// A lesson fills the screen and does not scroll as a page: the picture, the status and the
// controls stay put, and one panel at a time is shown below them, chosen with the tabs at
// the bottom. A panel scrolls inside itself only if its content is longer than the space.
import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, Text, View, useWindowDimensions } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Icon, OnScreen } from './Mascot';
import { Counters } from './Counters';
import { useSpot } from './spots';
import { Shift, useShift } from './Motion';
import { between } from './core/transitions';
import { useWay } from './useWay';
import { ask } from './asks';
import { useTourTab, useTouring } from './calm';
import { CONCEPTS } from './concepts';
import { inQuiz, placeOf } from './core/journey';
import { Begin } from './Begin';
import { Meet, useMeeting } from './Meet';
import { useFlow } from './useFlow';
import { useJourney } from './useJourney';
import { ReadPage } from './ReadAloud';
import { listWords } from './core/pageWords';

// The younger classes get three tabs.
const EASY_TABS = { ideas: 'Story', watch: 'Watch', quiz: 'Quiz' };

// Keeps a panel alive while it is hidden, so that what you did in it is still there when
// you come back, without redrawing it while it cannot be seen.
function Keep({ visible, fill, render, shift }) {
  const drawn = useRef(null), seen = useContext(OnScreen) && visible;
  if (visible) drawn.current = render();
  if (fill) return <OnScreen.Provider value={seen}><View style={{ flex: 1, display: visible ? 'flex' : 'none' }}><Shift shift={visible ? shift : null}>{drawn.current}</Shift></View></OnScreen.Provider>;
  return (
    <OnScreen.Provider value={seen}><View style={{ flex: 1, display: visible ? 'flex' : 'none' }}><Shift shift={visible ? shift : null}><ScrollView style={{ flex: 1 }} contentContainerStyle={{ paddingBottom: 16 }}>{drawn.current}</ScrollView></Shift></View></OnScreen.Provider>
  );
}

// Whether the lesson is shown wide. Then the ideas fill the whole screen, and what is around them
// otherwise comes from here: { rail, bottom, edge }, the tabs at the side and what the screen itself
// takes at its edges. Null when upright.
export const WideFrame = createContext(null);
// Opens a lesson by its key, from anywhere inside another one.
export const OpenLesson = createContext(null);
const RAIL = 78;
// The room of one column when the window is wide: `width` and `height` for a lesson, or null.
export const wideRoom = (width, height) => (width > height && height < 700 ? { width: Math.floor((width - RAIL) / 2), height: Math.round(height * 1.7) } : null);

// A tab with `say` gets a speaker button that reads what it gives. `follow` and `next` are for what is read by itself, see ReadPage.
// A tab can be `quiet` (hides the status and controls, for the introduction) and `fill`
// (lays out its own space and does its own scrolling). `alone` leaves out the picture too.
// What each step of a lesson is called on its menu, and the picture it has.
const STEP = {
  lesson: { icon: 'ideas', title: 'Take the lesson again', tab: 'ideas' }, before: { icon: 'inside', title: 'See what it will learn', tab: 'watch' }, train: { icon: 'watch', title: 'Train the model', tab: 'watch' }, quiz: { icon: 'quiz', title: 'Take the quiz', tab: 'quiz' }, labs: { icon: 'lab', title: 'Go to the labs', tab: 'lab' },
  deep: { icon: 'challenge', title: 'Take the deep dive quiz', tab: 'quiz' }, hard: { icon: 'lab', title: 'Take the advanced lab', tab: 'lab' }, tune: { icon: 'design', title: 'Improve the model', tab: 'design' },
};

// The parts of a lesson that are no step of it. They are listed below the steps, and nothing waits for them.
const MORE = {
  inside: ['Look inside the model', 'What it holds while it works.'], scores: ['See the scores', 'How well the model is doing.'], test: ['Try the model', 'Give it something of your own.'],
  attempts: ['See every try', 'Watch an attempt again, or test it from a mixed-up start.'], design: ['Read why it is built this way', 'The reasons behind its settings.'],
};

const MENU = { title: 'What would you like to do?', about: 'You have read this lesson. Its steps come in this order.', fresh: 'These are the steps of this lesson, in their order.', more: 'Also in this lesson' };

// `lesson` is the lesson's own key. With it, the parts of the lesson keep their order (see core/flow.js):
// a tab that is not open yet is locked, and a lesson opens on a menu of its steps instead of beginning to read.
// The title brings that menu back at any time. Only the story of the youngest begins at once, until it was read. `direct` says that it was opened for something particular, such as
// one of its ideas: then there is no menu. `train(on)` starts and pauses the training of its model: a model that has
// an explanation (see Meet.js) shows it in front of its first training, and again when asked. After it comes the model before its
// training (see Begin.js). `design('settings')` or `design('why')` turns the tab Design to one of its two sides.
export function LessonShell({ c, width, height, bottom, room, title, onBack, stage, status, transport, tabs: all, tab, setTab, lesson, direct, train, design }) {
  const flow = useFlow(lesson || 'basics'), { journey } = useJourney(), touring = useTouring(), seen = useContext(OnScreen), way = useWay();
  const shut = (key) => !!lesson && ((key === 'quiz' && !flow.open.quiz) || (key === 'lab' && !flow.open.labs));
  const [hint, setHint] = useState(null); // what a locked tab is waiting for, said until it is closed
  // The menu comes each time the lesson is opened, when nothing particular was asked for.
  // It is decided before anything is drawn, so that the lesson behind it never begins to speak.
  const wanted = () => !!lesson && (flow.read || !way.easy) && !direct && !touring && !inQuiz(journey, lesson);
  const [menu, setMenu] = useState(() => seen && wanted()), was = useRef(seen);
  // each time it comes into view again: decided while drawing, not after it
  if (seen && !was.current && menu !== wanted()) setMenu(wanted());
  was.current = seen;
  useEffect(() => { if (!seen) setHint(null); }, [seen]);
  useEffect(() => { if (direct || touring) setMenu(false); }, [direct, touring]);
  const meeting = useMeeting(lesson), [again, setAgain] = useState(null), // 'meet' or 'begin', when it was asked for
     edge = useSafeAreaInsets(), screen = useWindowDimensions();
  // Before its first training the model is explained, in the place of the training itself.
  const part = again || meeting.due, met = () => {
    meeting.pass(part);
    if (again) { setAgain(null); return; }
    if (part === 'begin' || meeting.looked) train(true); // or else the second part comes next
  };
  const explained = (t) => {
    if (t.key !== 'watch' || !train || !meeting.has || touring) return t;
    if (part) {
      const Part = part === 'meet' ? Meet : Begin, words = again ? { finish: 'Back to the training', skip: 'Back to the training' } : part === 'meet' && !meeting.looked ? { finish: 'Next: what it will learn ›', skip: 'Skip the explanation' } : {};
      return { ...t, say: undefined, quiet: true, alone: true, fill: true, render: () => <Part key={`${part} ${again}`} lesson={lesson} c={c} side={!!room} room={room ? { wide: screen.width - RAIL - edge.left - edge.right, high: screen.height } : { wide: width, high: height }} onDone={met} {...words} /> };
    }
    return { ...t, top: <Pressable onPress={() => { train(false); setAgain('meet'); }} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 48, borderRadius: 14, paddingHorizontal: 8, backgroundColor: c.panel, justifyContent: 'center', alignItems: 'center', opacity: pressed ? 0.75 : 1 })}><Text style={{ color: c.accent, fontSize: 16, fontWeight: '800' }}>Explain this model again</Text></Pressable> };
  };
  // Above the training stands what it is for in the order of the lesson, and, once it is done, the way on to the quiz.
  const led = (t) => {
    if (t.key !== 'watch' || !lesson || touring || (!way.easy && part)) return t;
    const lead = t.busy ? null : !flow.trained ? flow.strict && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '700', paddingHorizontal: 16, paddingTop: 10 }}>{flow.steps.find((step) => step.key === 'train').note} A higher speed gets there sooner.</Text>
      : flow.open.quiz && !flow.quizDone && <Pressable onPress={() => { train(false); setTab('quiz'); }} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 48, borderRadius: 14, marginHorizontal: 16, marginTop: 10, paddingHorizontal: 12, backgroundColor: c.accent, justifyContent: 'center', alignItems: 'center', opacity: pressed ? 0.75 : 1 })}><Text style={{ color: c.onAccent, fontSize: 16, fontWeight: '800' }}>The model is trained: take the quiz ›</Text></Pressable>;
    return { ...t, render: () => <>{lead || null}{t.render()}</> };
  };
  // The training pauses while it is read, so that the words on the screen stay the ones that are heard.
  // While a model trains, its numbers and pictures come first on that page, and this line stands below them.
  const read = (t) => (!t.say && !t.top ? t : { ...t, render: () => { const tools = <ReadPage key="tools" text={t.say} when={[t.key]} c={c} grade={way.grade} before={t.key === 'watch' && train ? () => train(false) : undefined} follow={t.follow} next={t.next}>{t.top}</ReadPage>, page = <View key="page">{t.render()}</View>; return t.key === 'watch' && !way.easy && !t.fill ? [page, tools] : t.fill ? <>{tools}{t.render()}</> : [tools, page]; } });
  const tabs = way.easy ? all.filter((t) => EASY_TABS[t.key] || t.easy).map((t) => ({ ...t, label: EASY_TABS[t.key] || t.label })).map(led).map(read) : all.map(explained).map(led).map(read);
  // While the tour shows this lesson, the part it speaks about is in view, whatever tab was open.
  const tourTab = useTourTab(), shownTab = touring && tabs.some((t) => t.key === tourTab) ? tourTab : tab;
  const current = tabs.find((t) => t.key === shownTab) || tabs[0];
  // From one part to another, in the order of the tabs: the menu stands before all of them. It moves and
  // sounds in the same way whoever asked for it, except while the tour goes through the parts.
  const [shift, go] = useShift(), spotNow = menu ? -1 : tabs.indexOf(current), stood = useRef(spotNow), shown = useRef(false);
  // where a lesson stands when it opens is part of its opening, not a step of its own
  useLayoutEffect(() => { if (seen && shown.current && !touring) go(between(stood.current, spotNow)); stood.current = spotNow; shown.current = seen; }, [spotNow, seen]);
  const backSpot = useSpot('lesson-back'), tabsSpot = useSpot('lesson-tabs');
  const [visited, setVisited] = useState([current.key]);
  useEffect(() => { setVisited((list) => (list.includes(current.key) ? list : [...list, current.key])); }, [current.key]);
  // `room` is the real window when it is wide: the tabs go to the side, and the picture and the panel
  // stand next to each other. It is the same tree both ways, so nothing starts again when the phone is turned.
  const wide = !!room, full = wide && current.key === 'ideas' && !menu;
  // while the menu is shown, nothing of the lesson itself is: no picture, no status, no controls
  // The settings and the comparison of models (`whole`) take the whole page, too: what is trained is seen under Watch.
  const whole = current.key === 'design' || !!current.whole, quiet = current.quiet || (!wide && whole);
  const showStage = !menu && !current.alone && (wide ? !current.quiet : !whole && !(quiet && height < 780)), beside = !menu && (!current.quiet || showStage);
  // what the locked tab is waiting for, in the words of its step
  const waiting = hint ? (flow.steps.find((step) => step.key === (hint === 'lab' ? 'labs' : hint)) || {}).note : null;
  // The menu of a lesson that was read before: its steps in their order, each with how it stands.
  const key = way.key(lesson || 'basics'), place = lesson && CONCEPTS[key] ? placeOf(journey, key, CONCEPTS[key].length) : null, going = !!place && (place.idea > 0 || place.line > 0);
  const choose = (step) => { setMenu(false); setHint(null); if (step.key === 'deep') ask(lesson, 'deep'); if (step.key === 'tune') design('settings'); setAgain(step.key === 'before' && !meeting.due ? 'begin' : null); setTab(STEP[step.key].tab); };
  const listed = flow.steps.filter((step) => tabs.some((t) => t.key === STEP[step.key].tab));
  const nameOf = (step) => (step.key === 'lesson' && going ? 'Go on with the lesson' : step.key === 'lesson' && !flow.read ? 'Start the lesson' : step.key === 'before' && step.state === 'done' ? 'See it untrained again' : step.key === 'train' && step.state === 'done' ? 'Train the model again' : step.key === 'quiz' && /^Best/.test(step.note) ? 'Take the quiz again' : STEP[step.key].title);
  const noteOf = (step) => (step.key === 'lesson' && going ? `You were at idea ${place.idea + 1} of ${CONCEPTS[key].length}.` : step.note);
  const about = flow.read ? MENU.about : MENU.fresh, more = tabs.filter((t) => MORE[t.key]).map((t) => ({ key: t.key, name: t.key === 'test' && t.label !== 'Test' ? t.label : MORE[t.key][0], note: MORE[t.key][1] }));
  const openMenu = () => { if (train) train(false); setHint(null); setMenu(true); };
  const steps = menu && (
    <ScrollView style={{ flex: 1 }} contentContainerStyle={{ padding: 16, paddingBottom: 20 }}>
      <ReadPage c={c} grade={way.grade} when={['menu']} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => listWords(MENU.title, about, [...listed.map((step) => ({ name: nameOf(step), note: noteOf(step) })), ...more])}>
        <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 27, fontWeight: '800' }}>{MENU.title}</Text>
      </ReadPage>
      <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 2 }}>{about}</Text>
      <View style={{ gap: 8, marginTop: 12 }}>
        {listed.map((step) => {
          const locked = step.state === 'locked', now = step.state === 'now';
          const name = nameOf(step), note = noteOf(step);
          return (
            <Pressable key={step.key} testID={`flow-${step.key}`} onPress={() => choose(step)} disabled={locked} accessibilityRole="button" accessibilityState={{ disabled: locked }} accessibilityLabel={`${name}. ${note}`}
              style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 64, borderRadius: 16, borderWidth: 2, borderColor: now ? c.accent : step.state === 'done' ? c.best : c.line, backgroundColor: now ? c.accent : c.panel, paddingHorizontal: 12, paddingVertical: 8, opacity: locked ? 0.55 : pressed ? 0.85 : 1 })}>
              <View style={{ width: 46, height: 46, borderRadius: 23, alignItems: 'center', justifyContent: 'center', backgroundColor: c.page }}><Icon name={locked ? 'lock' : STEP[step.key].icon} size={30} /></View>
              <View style={{ flex: 1 }}>
                <Text style={{ color: now ? c.onAccent : c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{name}</Text>
                <Text style={{ color: now ? c.onAccent : c.soft, fontSize: 14, lineHeight: 19 }}>{note}</Text>
              </View>
              <Text style={{ color: now ? c.onAccent : step.state === 'done' ? c.best : c.ink, fontSize: 22, fontWeight: '800' }}>{step.state === 'done' ? '✓' : locked ? '' : '›'}</Text>
            </Pressable>
          );
        })}
      </View>
      {more.length > 0 && <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800', marginTop: 18 }}>{MENU.more}</Text>}
      {more.map(({ key: part, name, note }) => (
        <Pressable key={part} testID={`more-${part}`} onPress={() => { setMenu(false); setHint(null); if (part === 'design') design('why'); setTab(part); }} accessibilityRole="button" accessibilityLabel={`${name}. ${note}`}
          style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 52, borderRadius: 16, borderWidth: 1, borderColor: c.line, paddingHorizontal: 12, paddingVertical: 6, marginTop: 8, opacity: pressed ? 0.75 : 1 })}>
          <Icon name={part} size={28} />
          <View style={{ flex: 1 }}>
            <Text style={{ color: c.ink, fontSize: 16, lineHeight: 21, fontWeight: '700' }}>{name}</Text>
            <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{note}</Text>
          </View>
          <Text style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>›</Text>
        </Pressable>
      ))}
    </ScrollView>
  );
  const fixed = (
    <>
      {showStage && stage}
      {!quiet && !menu && status}
      {!quiet && !menu && transport}
    </>
  );
  const bar = (
    <View ref={tabsSpot} collapsable={false} accessibilityRole="tablist" style={wide ? { flex: 1, justifyContent: 'space-evenly' } : { flexDirection: 'row', borderTopWidth: 1, borderColor: c.line, paddingBottom: bottom, backgroundColor: c.page }}>
      {tabs.map((t) => {
        const on = t.key === current.key;
        return (
          <Pressable key={t.key} onPress={() => { if (shut(t.key)) { setHint(t.key); return; } setHint(null); setMenu(false); setTab(t.key); }} role="tab" aria-selected={on} accessibilityLabel={shut(t.key) ? `${t.label}, locked` : t.label}
            style={{ alignItems: 'center', justifyContent: 'center', borderColor: on ? c.accent : 'transparent', ...(wide ? { minHeight: 44, flexShrink: 1, borderLeftWidth: 3 } : { flex: 1, height: 58, gap: 2, borderTopWidth: 3 }) }}>
            <Icon name={shut(t.key) ? 'lock' : t.key} size={24} style={{ opacity: on ? 1 : shut(t.key) ? 0.45 : 0.6 }} />
            <Text numberOfLines={1} style={{ color: on ? c.accent : c.soft, fontSize: wide || tabs.length > 5 ? 13 : 14, fontWeight: on ? '800' : '600' }}>{t.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
  // Seven parts and the counters do not fit one under the other on a phone that lies on its side. The last
  // parts would be below the edge, so the counters make room.
  const crowded = screen.height - bottom < 44 + 84 + 44 * tabs.length;
  const back = (
    <Pressable ref={backSpot} onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
      <Text numberOfLines={1} style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>{wide ? '‹ Back' : '‹ Lessons'}</Text>
    </Pressable>
  );
  // upright, the title shares its line with the counters: a long one is set smaller and may take two lines
  const long = !wide && title.length > 13, tiny = long && width < 350;
  // The title brings back the menu with the steps of the lesson.
  const words = <Text accessibilityRole="header" numberOfLines={wide ? 1 : 2} style={{ flexShrink: 1, color: c.ink, fontSize: tiny ? 13 : long ? 15 : 18, lineHeight: tiny ? 17 : long ? 19 : 24, fontWeight: '800', textAlign: wide ? 'left' : 'right', paddingRight: 8, ...(wide ? { paddingLeft: 16, paddingTop: 8 } : {}) }}>{title}</Text>;
  const heading = lesson && !menu ? <Pressable onPress={openMenu} accessibilityRole="button" accessibilityLabel={`${title}: the steps of this lesson`} style={({ pressed }) => ({ flex: wide ? undefined : 1, minHeight: 44, flexDirection: 'row', alignItems: 'center', justifyContent: wide ? 'flex-start' : 'flex-end', opacity: pressed ? 0.6 : 1 })}>{words}<Text style={{ color: c.accent, fontSize: 15, fontWeight: '800', paddingTop: wide ? 8 : 0, paddingRight: 6, marginLeft: -4 }}>▾</Text></Pressable> : <View style={{ flex: wide ? undefined : 1 }}>{words}</View>;
  const rail = wide && <View key="top" style={{ width: RAIL, borderRightWidth: 1, borderColor: c.line, paddingBottom: bottom, backgroundColor: c.page, zIndex: 20 }}>{back}{!crowded && <Counters c={c} spot="lesson-counters" small stacked far={120} />}{bar}</View>;
  return (
    <WideFrame.Provider value={wide ? { rail, bottom, edge } : null}>
      <View style={wide ? { flex: 1, flexDirection: 'row' } : { flex: 1, width, alignSelf: 'center' }}>
        {wide
          ? !full && rail
          : <View key="top" style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8, zIndex: 20 }}>{back}{heading}<Counters c={c} spot="lesson-counters" small far={Math.min(260, Math.round(height * 0.4))} /></View>}
        {wide ? !full && beside && <View key="fixed" style={{ width, paddingBottom: bottom + 8 }}>
          <ScrollView style={{ flex: 1 }}>{heading}{showStage && stage}{!current.quiet && status}</ScrollView>
          {!current.quiet && transport}
        </View> : <View key="fixed">{fixed}</View>}
        <View key="panel" style={{ flex: 1, borderColor: c.line, ...(wide ? { borderLeftWidth: full || !beside ? 0 : 1 } : { borderTopWidth: 1, marginTop: stage && !current.alone ? 8 : 0 }), ...(full ? { marginLeft: -edge.left, marginRight: -edge.right } : {}) }}>
          {tabs.filter((t) => visited.includes(t.key) || t.key === current.key).map((t) => (
            <Keep key={t.key} visible={t.key === current.key && !menu} fill={t.fill} render={t.render} shift={shift} />
          ))}
          {menu && steps}
        </View>
        {!wide && !!hint && (
          <View key="hint" accessibilityLiveRegion="polite" style={{ flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 14, paddingVertical: 10, backgroundColor: c.panel, borderTopWidth: 1, borderColor: c.line }}>
            <Icon name="lock" size={26} />
            <Text style={{ flex: 1, color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700' }}>{waiting}</Text>
            <Pressable onPress={() => setHint(null)} accessibilityRole="button" accessibilityLabel="Close this note" style={{ minWidth: 44, minHeight: 44, alignItems: 'center', justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '800' }}>OK</Text></Pressable>
          </View>
        )}
        {!wide && <View key="bar">{bar}</View>}
      </View>
    </WideFrame.Provider>
  );
}
