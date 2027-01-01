// The home screen: a page for today, then a page for each level with its lessons (see Pager.js).
import { testingOn } from './core/edition';
import { APP } from './core/names';
import { createContext, useContext, useEffect, useRef, useState } from 'react';
import { Pressable, Text, View, useWindowDimensions } from 'react-native';
import { Counters } from './Counters';
import { RING, Ring, ringColours } from './Ring';
import { ringOf } from './core/ring';
import { useMover, useSpot } from './spots';
import { useGuiding } from './calm';
import { standing as labStanding } from './core/labs';
import { OWED, wasTrained } from './core/owed';
import { trains } from './path';
import { useOwed } from './useOwed';
import { labsOf } from './labs';
import { MuteButton } from './Mute';
import { Pager } from './Pager';
import { Icon, Mascot, OnScreen } from './Mascot';
import { Prop, hasProp } from './Prop';
import { passed } from './path';
import { inQuiz } from './core/journey';
import { enough, lockedOf, needOf, starsOf, starsText } from './core/stars';
import { partAt } from './core/pages';
import { baseOf, gradeOf, choiceName } from './classes';
import { useName } from './useName';
import { Avatar } from './Avatar';
import { useTurns } from './useTurns';
import { useWay } from './useWay';
import { useStored } from './store';
import { CONCEPTS } from './concepts';
import { useJourney } from './useJourney';
import { Bookmarks, lessonShare, overall } from './Progress';
import { Bar, Rise } from './Motion';

// Tells its children whenever the list has been scrolled, so that each can see if it is in view.
const Scrolled = createContext(null);
function useInView() {
  const ref = useRef(null), scrolled = useContext(Scrolled), here = useContext(OnScreen), { height } = useWindowDimensions(), [seen, setSeen] = useState(false);
  useEffect(() => {
    const look = () => { if (ref.current) ref.current.measureInWindow((x, y, w, h) => setSeen(h > 0 && y < height - 40 && y + h > 40)); };
    const first = setTimeout(look, 400); // once the screen has come to rest
    scrolled.add(look);
    return () => { clearTimeout(first); scrolled.delete(look); };
  }, [height, here]);
  return [ref, seen];
}

// A lesson is done when its quiz has the stars that the next lesson asks for, and it stays done:
// reading it again, or a weaker quiz later, does not take that away. `again` says where it is being
// read once more, `hard` is the best score of its challenge quiz, and `lockedBy` names the lesson that
// has to get its stars first.
const STARS = ['☆☆☆', '★☆☆', '★★☆', '★★★'];
// How a lesson stands, in the words of its card and of a screen reader.
function standing({ lesson, best, going, far = 0, next, skipped, again, need = 1, hard, lockedBy, lab, owes = null, gateOwes = null }) {
  const stars = starsOf(best), reached = enough(best, need), done = reached && !owes, wants = need === 1 ? '1 star' : `${need} stars`;
  const state = lockedBy ? (gateOwes ? `Locked: ${OWED[gateOwes].there(lockedBy)}` : `Locked: needs ${wants} in "${lockedBy}"`) : best ? `${done ? '✓ Done · ' : ''}${STARS[stars]} · quiz ${best.right} of ${best.of}${reached ? (owes ? ` · ${OWED[owes].here}` : '') : ` · needs ${wants}`}` : going || far > 0 ? 'In progress' : next ? 'Up next' : skipped ? 'You may skip this one' : null;
  const said = lockedBy ? state : best ? `${done ? 'Done, ' : ''}${starsText(stars)}, quiz ${best.right} of ${best.of}${reached ? (owes ? `, ${OWED[owes].here}` : '') : `, needs ${wants}`}` : state;
  const label = `${lesson.name}. ${lesson.kind ? `${lesson.kind}. ` : ''}${lesson.about}${said ? ` ${said}.` : ''}${hard ? ` Deep dive quiz ${hard.right} of ${hard.of}.` : ''}${lab && lab.tried ? ` Labs passed: ${lab.passed} of ${lab.of}.` : ''}${best && again ? ` ${again}.` : ''}`;
  return { stars, done, state, label };
}
function Card(given) {
  const { lesson, best, far = 0, next, again, hard, lockedBy, open, c, lab } = given, { done, state, label } = standing(given), [ref, seen] = useInView();
  return (
    <Pressable ref={ref} onPress={() => open(lesson.key)} disabled={!!lockedBy} accessibilityRole="button" accessibilityState={{ disabled: !!lockedBy }} accessibilityLabel={label}
      style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, marginTop: 10, borderRadius: 16, overflow: 'hidden', backgroundColor: c.panel, borderWidth: 2, borderColor: next ? c.accent : c.panel, opacity: lockedBy ? 0.55 : pressed ? 0.85 : 1, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
      <View style={{ width: 88, alignSelf: 'stretch', minHeight: 88, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center' }}>
        {hasProp(lesson.key) ? <Prop name={lesson.key} size={82} rounds={2} still={!seen} /> : <Mascot pose={lesson.pose || (lesson.key === 'school' ? 'read' : 'point')} size={80} />}
      </View>
      <View style={{ flex: 1, paddingVertical: 7, paddingRight: 12 }}>
        {!!(state || lesson.kind) && <Text style={{ color: done ? c.best : next ? c.accent : c.soft, fontSize: 13, fontWeight: '700' }}>{state || lesson.kind}</Text>}
        <Text numberOfLines={2} style={{ color: c.ink, fontSize: 18, lineHeight: 22, fontWeight: '800' }}>{lesson.name}</Text>
        <Text numberOfLines={2} style={{ color: c.soft, fontSize: 14, lineHeight: 18, marginTop: 1 }}>{lesson.about}</Text>
        {!!hard && <Text style={{ color: c.ink, fontSize: 13, lineHeight: 17, fontWeight: '700', marginTop: 3 }}>Deep dive quiz {hard.right} of {hard.of}</Text>}
        {!!lab && lab.tried > 0 && <Text style={{ color: c.ink, fontSize: 13, lineHeight: 17, fontWeight: '700', marginTop: 3 }}>Labs passed: {lab.passed} of {lab.of}</Text>}
        {!!best && !!again && <Text style={{ color: c.accent, fontSize: 13, lineHeight: 17, fontWeight: '700', marginTop: 3 }}>{again}</Text>}
        {far > 0 && !best && !lockedBy && <View style={{ marginTop: 7 }}><Bar value={far} c={c} height={7} back={c.line} /></View>}
      </View>
    </Pressable>
  );
}

// The way has three sections, named after the parts of a network: what goes in, what happens inside,
// and what comes out into the world. Each holds several layers, which are the levels of path.js.
const SECTIONS = [
  { name: 'Input layer', about: 'Foundations: what AI is, data, and the first models.', upTo: 2 },
  { name: 'Hidden layers', about: 'Inside: language, learning by doing, making new things, and chatbots.', upTo: 6 },
  { name: 'Output layer', about: 'Out in the world: real projects and AI at work.', upTo: 99 },
];
const sectionOf = (level) => SECTIONS.find((s) => level <= s.upTo);

// The way through the lessons, drawn as a small neural network: each lesson is a neuron, and the wire to
// the next one lights up when the lesson is done. A level begins with its emblem. The lesson to go on
// with is larger, and what is still locked is grey with a padlock.
const STEP = 172, STONE = 92, SWAY = [0, 0.26, 0, -0.26]; // from one lesson to the next, the size of a neuron, and how far each stands from the middle
const placeOnPath = (index, width) => ({ x: width / 2 + SWAY[index % SWAY.length] * width, y: STEP * index + STONE / 2 + 8 });
function Neuron({ given, at, c }) {
  const { lesson, next, hard, lockedBy, again, best, open, ring } = given, { stars, label } = standing(given), size = next ? STONE + 14 : STONE;
  return (
    <Pressable onPress={() => open(lesson.key)} disabled={!!lockedBy} accessibilityRole="button" accessibilityState={{ disabled: !!lockedBy }} accessibilityLabel={label}
      style={({ pressed }) => ({ position: 'absolute', left: at.x - 85, top: at.y - size / 2 - RING, width: 170, alignItems: 'center', opacity: pressed ? 0.85 : 1, transform: [{ scale: pressed ? 0.97 : 1 }] })}>
      {/* the picture of the lesson, and around it the ring that says how far the lesson, its quiz and its labs are */}
      <View style={{ width: size + 2 * RING, height: size + 2 * RING, alignItems: 'center', justifyContent: 'center' }}>
        <Ring parts={ring} size={size} c={c} dim={!!lockedBy} />
        <View style={{ width: size - 4, height: size - 4, borderRadius: size / 2, borderWidth: next ? 3 : 0, borderColor: c.accent, backgroundColor: c.board, alignItems: 'center', justifyContent: 'center', overflow: 'hidden', opacity: lockedBy ? 0.5 : 1 }}>
          {hasProp(lesson.key) ? <Prop name={lesson.key} size={size - 22} rounds={2} still={!next} /> : <Mascot pose={lesson.pose || (lesson.key === 'school' ? 'read' : 'point')} size={size - 24} />}
        </View>
      </View>
      {!!lockedBy && <Icon name="lock" size={34} style={{ position: 'absolute', top: size - 30 + RING, left: 85 + size / 2 - 30 }} />}
      {!!hard && <Icon name="challenge" size={32} style={{ position: 'absolute', top: -4 + RING, left: 85 + size / 2 - 26 }} />}
      {next && !lockedBy && <View style={{ position: 'absolute', top: -16 + RING - 4, borderRadius: 10, paddingHorizontal: 10, paddingVertical: 2, backgroundColor: c.accent }}><Text style={{ color: c.onAccent, fontSize: 13, fontWeight: '800' }}>{best ? 'Go on' : 'Start'}</Text></View>}
      {!!best && <View style={{ flexDirection: 'row', gap: 1, marginTop: 3, backgroundColor: c.page, borderRadius: 10, paddingHorizontal: 4 }}>{[1, 2, 3].map((n) => <Icon key={n} name={n <= stars ? 'star' : 'starOff'} size={20} />)}</View>}
      <Text numberOfLines={2} style={{ color: lockedBy ? c.soft : c.ink, fontSize: 15, lineHeight: 19, fontWeight: '800', textAlign: 'center', marginTop: best ? 1 : 4, backgroundColor: c.page, borderRadius: 8, overflow: 'hidden', paddingHorizontal: 6 }}>{lesson.name}</Text>
      {!!best && !!again && <Text numberOfLines={1} style={{ color: c.accent, fontSize: 12, fontWeight: '700' }}>{again}</Text>}
    </Pressable>
  );
}
// The wire between two neurons: lit when the first of them is done.
function Wire({ from, to, lit, c }) {
  const dx = to.x - from.x, dy = to.y - from.y, long = Math.sqrt(dx * dx + dy * dy);
  return (
    <View accessible={false} aria-hidden style={{ position: 'absolute', left: (from.x + to.x) / 2 - long / 2, top: (from.y + to.y) / 2 - 4, width: long, height: 8, borderRadius: 4, backgroundColor: lit ? c.best : c.line, transform: [{ rotate: `${Math.atan2(dy, dx)}rad` }] }}>
      {[0.3, 0.5, 0.7].map((share) => <View key={share} style={{ position: 'absolute', left: long * share - 3, top: 1, width: 6, height: 6, borderRadius: 3, backgroundColor: lit ? c.page : c.panel }} />)}
    </View>
  );
}
function LevelPath({ level, index, cards, width, done, c }) {
  const spots = cards.map((_, i) => placeOnPath(i, width)), allStars = cards.reduce((sum, g) => sum + starsOf(g.best), 0);
  return (
    <View style={{ width: '100%', alignItems: 'center', marginTop: 10 }}>
      <View style={{ width: '100%', flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 18, backgroundColor: c.panel, padding: 10 }}>
        <Icon name={`emblem${index % 8}`} size={62} />
        <View style={{ flex: 1 }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 19, lineHeight: 24, fontWeight: '800' }}>{level.name}</Text>
          {!!level.about && <Text numberOfLines={2} style={{ color: c.soft, fontSize: 14, lineHeight: 18 }}>{level.about}</Text>}
          <Text style={{ color: done === cards.length ? c.best : c.accent, fontSize: 13, fontWeight: '800', marginTop: 2 }}>{done} of {cards.length} done · {allStars} of {3 * cards.length} stars</Text>
        </View>
      </View>
      <View style={{ width, height: STEP * cards.length + 10, marginTop: 14 }}>
        {cards.slice(1).map((g, i) => <Wire key={g.lesson.key} from={spots[i]} to={spots[i + 1]} lit={enough(cards[i].best, g.need) && !cards[i].owes} c={c} />)}
        {cards.map((g, i) => <Neuron key={g.lesson.key} given={g} at={spots[i]} c={c} />)}
      </View>
    </View>
  );
}

export function Home({ c, width, bottom, open, started, openSettings, openProgress, openMix, openWelcome, openProfiles, entered }) {
  const many = useStored('profiles')[0].list.length > 1;
  const way = useWay(), [learner] = useStored('learner'), { called } = useName();
  const [progress] = useStored('progress'), watchers = useRef(new Set()).current, wait = useRef(null);
  // Where the Network page is scrolled to: the layer at its top is named in a bar that stays, with its section.
  const tops = useRef({}).current, [here, setHere] = useState(null);
  const moved = (e) => {
    if (e && e.nativeEvent && e.nativeEvent.contentOffset) { const at = partAt(Object.entries(tops), e.nativeEvent.contentOffset.y); if (at !== here) setHere(at); }
    clearTimeout(wait.current); wait.current = setTimeout(() => watchers.forEach((look) => look()), 90);
  };
  const turns = useTurns();
  const muteSpot = useSpot('mute'), settingsSpot = useSpot('settings'), progressSpot = useSpot('progress'), nextSpot = useSpot('next'), pagesSpot = useSpot('pages'), viewSpot = useSpot('home-view'), mover = useRef(null), guiding = useGuiding();
  useMover('home', mover);
  const { journey, streak, points, today, rank } = useJourney(), [settings] = useStored('settings'), { goal, stars: chosen } = settings, testing = testingOn(settings), stars = testing ? 0 : chosen, [challenges] = useStored('challenges'), [labs] = useStored('labs'), [reads] = useStored('reads'), all = overall(way, journey, progress), badges = Object.keys(journey.earned).length;
  // Only worth continuing if the ideas were left in the middle.
  const last = journey.last && gradeOf(journey.last.lesson) === way.grade && CONCEPTS[journey.last.lesson] && journey.last.idea > 0 && journey.last.idea < CONCEPTS[journey.last.lesson].length - 1 ? journey.last : null;
  const quiz = !!last && inQuiz(journey, baseOf(last.lesson)); // it was left while its quiz was open
  // What comes next is the first lesson without the stars that are asked for. What follows it is locked
  // until then, except lessons that were taken before (see core/stars.js).
  // A lesson also asks for the training of its model, and for two stars in one of its labs, where stars are asked for at all.
  const { owed } = useOwed(), owes = (l) => owed(l.key);
  // The ring of a lesson: how far the lesson itself, its training, its quiz and its labs are.
  const ringFor = (l) => { const key = way.key(l.key), ideas = (CONCEPTS[key] || []).length; return ringOf({ heard: journey.heard[key] || 0, ideas, read: !!reads.done[l.key] || !!progress[key], trains: trains(l.key), trained: wasTrained(journey, l.key), quiz: progress[key], need: needOf(stars), quizzing: inQuiz(journey, l.key), labs: way.easy ? [] : labsOf(l.key), labBest: labs.best }); };
  const finished = (l) => enough(progress[way.key(l.key)], needOf(stars)) && !owes(l);
  const order = way.lessons, need = needOf(stars), { locked, gate } = lockedOf(order.map((l) => ({ key: way.key(l.key), ready: !owes(l) })), progress, need, way.start);
  const open_ = (l) => !finished(l), next = (gate && order.find((l) => way.key(l.key) === gate.key)) || order.find(open_);
  const missed = journey.missed.filter((m) => gradeOf(m.lesson) === way.grade).length;
  // Where a lesson is being gone through once more: at one of its ideas, or in its quiz.
  const again = (lesson) => { const at = (journey.places || {})[way.key(lesson.key)], ideas = CONCEPTS[way.key(lesson.key)]; return inQuiz(journey, lesson.key) ? 'Taking the quiz again' : at && ideas && at.idea < ideas.length && (at.idea > 0 || at.line > 0) ? `Reading it again: idea ${at.idea + 1} of ${ideas.length}` : null; };
  const given = (lesson) => ({ lesson, need, ring: ringFor(lesson), owes: owes(lesson), gateOwes: next && enough(progress[way.key(next.key)], need) ? owes(next) : null, lab: way.easy ? null : labStanding(labs.best, labsOf(lesson.key).map((l) => l.id)), hard: challenges.best[way.key(lesson.key)], lockedBy: locked.has(way.key(lesson.key)) && next ? next.name : null, again: again(lesson), best: progress[way.key(lesson.key)], going: started.includes(way.key(lesson.key)), far: lessonShare(way.key(lesson.key), journey, progress), next: lesson === next, skipped: order.indexOf(lesson) >= 0 && order.indexOf(lesson) < way.start, open, c });
  const card = (lesson) => <Card key={lesson.key} {...given(lesson)} />;
  const done = order.filter(finished).length;
  const { width: across, height: tall } = useWindowDimensions(), wide = across >= 640 && across > tall;
  // One page for today, one for each level, and one for what was saved or comes later: moved sideways, not scrolled.
  const levels = way.levels.map((level, i) => ({ level, i, lessons: order.filter((l) => l.level === i) })).filter((l) => l.lessons.length > 0);
  // each page has its picture on its tab. What is not on the way is an extra, because it is known already, or
  // it is meant for older learners
  const spare = way.later.filter((l) => way.spare.includes(l.key)), older = way.later.filter((l) => !way.spare.includes(l.key));
  const pages = [['today', 'Today', 'Today', 'goals'], ['path', 'Network', 'The network: all lessons, layer by layer', 'inside'],
    ...(way.later.length > 0 ? [['later', older.length ? 'Later' : 'Extra', `${way.later.length} more ${way.later.length === 1 ? 'lesson' : 'lessons'}, not on your way`, 'challenge']] : []), ...(journey.marks.length > 0 ? [['saved', 'Saved', 'Bookmarks', 'bookmark']] : [])];
  // the layer named in the bar: where the page is scrolled to, and before any scrolling the one of the lesson to go on with
  const pinnedAt = levels.find(({ i }) => String(i) === String(here)) || levels.find(({ i }) => next && i === next.level) || levels[0];
  // Where the lesson to go on with stands on the path, so that the page opens there.
  const pathWidth = Math.min(width - 32, 400), before = levels.filter(({ i }) => next && i < next.level), inLevel = next ? order.filter((l) => l.level === next.level).indexOf(next) : 0;
  const nextAt = next ? before.reduce((sum, l) => sum + 122 + STEP * l.lessons.length + 60 * turns.filter((t) => t.level === l.i).length, 0) + STEP * inLevel - 40 : 0;
  // With several profiles there is one button more at the top. On a phone the buttons are then pictures
  // alone, so that the title keeps its room.
  const tight = many && width < 520;
  const [wanted, setPage] = useState('today'), page = pages.some(([key]) => key === wanted) ? wanted : 'today';
  // for the tour, the first page from its top: that is where the controls stand that it shows
  useEffect(() => { if (guiding) { setPage('today'); if (mover.current) mover.current.top(); } }, [guiding]);
  const cols = wide ? (across >= 840 ? 3 : 2) : 1;
  const box = (key, inside, share = cols) => <View key={key} style={{ width: `${100 / share}%`, paddingHorizontal: wide ? 6 : 0 }}>{inside}</View>;
  const heading = (name, about) => (
    <View style={{ width: '100%', paddingHorizontal: wide ? 6 : 0, marginTop: 8 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>{name}</Text>
      {!!about && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 20 }}>{about}</Text>}
    </View>
  );
  return (
    <Scrolled.Provider value={watchers}>
    <View style={{ flex: 1 }}>
      <View style={{ width, alignSelf: 'center', paddingHorizontal: 16, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: wide ? 6 : 14, marginBottom: 6 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, flexShrink: 1 }}>
          <Mascot pose="point" size={wide ? 44 : 56} />
          <Text accessibilityRole="header" numberOfLines={2} style={{ color: c.ink, flexShrink: 1, fontSize: width < 400 ? 21 : width < 440 ? 24 : 30, lineHeight: width < 400 ? 25 : width < 440 ? 28 : 34, fontWeight: '800' }}>{APP}</Text>
        </View>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          {many && <Pressable onPress={openProfiles} accessibilityRole="button" accessibilityLabel="Switch profile" style={{ minHeight: 44, borderRadius: 22, paddingLeft: 4, paddingRight: tight ? 4 : 12, flexDirection: 'row', alignItems: 'center', gap: 6, backgroundColor: c.panel }}><Avatar learner={learner} size={36} />{!tight && <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Switch</Text>}</Pressable>}
          <View ref={muteSpot} collapsable={false}><MuteButton c={c} /></View>
          <Pressable ref={settingsSpot} onPress={openSettings} accessibilityRole="button" accessibilityLabel="Settings" style={{ minHeight: 44, minWidth: 44, paddingHorizontal: tight ? 0 : 14, borderRadius: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 7, backgroundColor: c.panel }}>
            <Icon name="settings" size={tight ? 26 : 22} />
            {!tight && <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>Settings</Text>}
          </Pressable>
        </View>
      </View>
      <Counters c={c} spot="counters" onPress={openProgress} far={200} style={{ width: Math.min(width, 520), alignSelf: 'center', paddingHorizontal: 16, minHeight: 44, marginBottom: 4 }} />
      {/* said for as long as it is on, so that nobody takes an open app for the real order of things */}
      {testing && (
        <Pressable onPress={openSettings} accessibilityRole="button" accessibilityLabel="Testing mode is on: everything is open. Change it in Settings" style={{ width: Math.min(width, 520), alignSelf: 'center', flexDirection: 'row', alignItems: 'center', gap: 8, paddingHorizontal: 16, minHeight: 36, marginBottom: 4 }}>
          <Icon name="test" size={22} />
          <Text style={{ flex: 1, color: c.soft, fontSize: 13, lineHeight: 18, fontWeight: '700' }}>Testing mode: everything is open. Settings, Goals turns it off.</Text>
        </Pressable>
      )}
      <Pager tabsRef={pagesSpot} bodyRef={viewSpot} control={mover} pinned={page === 'path' && pinnedAt ? (
        <>
        <View accessible accessibilityLabel={`You are in: ${sectionOf(pinnedAt.i).name}, ${pinnedAt.level.name}`} style={{ flexDirection: 'row', alignItems: 'center', gap: 8, paddingHorizontal: 14, paddingVertical: 6, backgroundColor: c.accent }}>
          <Icon name={`emblem${pinnedAt.i % 8}`} size={26} />
          <Text numberOfLines={1} style={{ flex: 1, color: c.onAccent, fontSize: 15, fontWeight: '800' }}>{sectionOf(pinnedAt.i).name}  ›  {pinnedAt.level.name}</Text>
        </View>
              {/* what the ring around each lesson says */}
        <View accessible accessibilityLabel="The ring around a lesson shows what there is to do: the lesson, the training of its model, its quiz and its labs" style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 14, paddingVertical: 5, backgroundColor: c.page, borderBottomWidth: 1, borderColor: c.line }}>
          {[['lesson', 'Lesson'], ['train', 'Training'], ['quiz', 'Quiz'], ['labs', 'Labs']].map(([key, name]) => (
            <View key={key} style={{ flexDirection: 'row', alignItems: 'center', gap: 5 }}><View style={{ width: 18, height: 8, borderRadius: 4, backgroundColor: ringColours(c)[key] }} /><Text style={{ color: c.soft, fontSize: 13, fontWeight: '700' }}>{name}</Text></View>
          ))}
        </View>
        </>
      ) : null} offset={page === 'path' ? Math.max(0, nextAt) : 0} pages={pages} page={page} onPage={(to) => { setPage(to); moved(); }} c={c} bottom={bottom} row onScroll={moved} words={['The page before', 'The next page']} inner={{ width: wide ? '100%' : width, alignSelf: 'center', paddingHorizontal: wide ? 10 : 16 }}>
        {page === 'today' && <>
          {box('hello', <>
            {!!called && <Text style={{ color: c.ink, fontSize: 20, lineHeight: 26, fontWeight: '800', marginTop: 6 }}>{Object.keys(journey.days).length ? 'Welcome back' : 'Hello'}, {called}!</Text>}
            <Text style={{ color: c.soft, fontSize: 16, lineHeight: 22, marginTop: 4 }}>
              {way.easy ? 'Find out how machines learn!' : 'Learn how AI learns. Small models train on this device while you watch every step.'}
            </Text>
            {!!learner.level && (
              <Pressable onPress={openWelcome} accessibilityRole="button" accessibilityLabel={`${choiceName(learner)}. Change it`} style={{ alignSelf: 'flex-start', minHeight: 44, borderRadius: 22, paddingHorizontal: 16, marginTop: 8, flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: c.pop }}>
                <Text style={{ color: c.onPop, fontSize: 16, fontWeight: '800' }}>{choiceName(learner)}</Text><Text style={{ color: c.onPop, fontSize: 14, fontWeight: '600' }}>Change</Text>
              </Pressable>
            )}
            <Rise when={entered} delay={60}><Pressable ref={progressSpot} onPress={openProgress} accessibilityRole="button" accessibilityLabel={`Your progress: ${Math.floor(all * 100)} percent, ${done} of ${order.length} lessons done, ${streak} days in a row, ${badges} badges`}
              style={{ borderRadius: 18, backgroundColor: c.panel, padding: 14, marginTop: 12, gap: 9 }}>
              <View style={{ flexDirection: 'row', alignItems: 'baseline', justifyContent: 'space-between' }}>
                <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>Your progress: {Math.floor(all * 100)}%</Text>
                <Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>See all ›</Text>
              </View>
              <Bar value={all} c={c} height={12} back={c.line} />
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{done} of {order.length} lessons done  ·  {rank.name}</Text>
              <View>
                <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginBottom: 4 }}><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{today >= goal ? `Goal for today reached${called ? `, ${called}` : ''}` : 'Goal for today'}</Text><Text style={{ color: c.soft, fontSize: 14 }}>{today} of {goal} points</Text></View>
                <Bar value={Math.min(1, today / goal)} c={c} colour={c.bar} back={c.line} />
              </View>
            </Pressable></Rise>
          </>, wide ? 2 : 1)}
          {box('go', <>
            {last && (
              <Pressable onPress={() => (quiz ? open(baseOf(last.lesson)) : open(baseOf(last.lesson), last.idea))} accessibilityRole="button" style={{ borderRadius: 16, backgroundColor: c.accent, paddingHorizontal: 16, paddingVertical: 11, marginTop: 12 }}>
                <Text style={{ color: c.onAccent, fontSize: 13, fontWeight: '700' }}>Continue where you left off</Text>
                <Text style={{ color: c.onAccent, fontSize: 18, lineHeight: 23, fontWeight: '800' }}>{[...order, ...way.later].find((l) => l.key === baseOf(last.lesson)).name}, {quiz ? 'the quiz' : `idea ${last.idea + 1}`}</Text>
              </Pressable>
            )}
            {next ? <View ref={nextSpot} collapsable={false}>{card(next)}</View> : <Text style={{ color: c.ink, fontSize: 17, lineHeight: 24, fontWeight: '700', marginTop: 14 }}>Every lesson is done. Well done{called ? `, ${called}` : ''}!</Text>}
            {Object.keys(progress).some((l) => gradeOf(l) === way.grade) && (
              <Pressable onPress={openMix} accessibilityRole="button" style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 12, borderRadius: 16, backgroundColor: c.heroCard, paddingHorizontal: 14, paddingVertical: 8, marginTop: 12, transform: [{ scale: pressed ? 0.98 : 1 }] })}>
                <Prop name="mix" size={56} />
                <View style={{ flex: 1 }}>
                  <Text style={{ color: '#ffffff', fontSize: 18, lineHeight: 23, fontWeight: '800' }}>Fine-tuning</Text>
                  <Text style={{ color: '#ffffff', fontSize: 14, lineHeight: 19 }}>{missed ? `A short mix from all your lessons, with questions you missed before. ${missed} on the list.` : 'A short mix of questions from all lessons you have practised.'}</Text>
                </View>
              </Pressable>
            )}
            <Pressable onPress={() => setPage('path')} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', marginTop: 6 }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>The network: all lessons, layer by layer ›</Text></Pressable>
          </>, wide ? 2 : 1)}
        </>}
        {page === 'path' && <>
          {levels.map(({ level, i, lessons }, k) => (
            <View key={level.name} testID={`layer${i}`} onLayout={(e) => { tops[i] = e.nativeEvent.layout.y; }} style={{ width: '100%' }}>
              {(k === 0 || sectionOf(i) !== sectionOf(levels[k - 1].i)) && (
                <View style={{ marginTop: k === 0 ? 6 : 26, borderBottomWidth: 3, borderColor: c.accent, paddingBottom: 6 }}>
                  <Text accessibilityRole="header" style={{ color: c.accent, fontSize: 24, lineHeight: 30, fontWeight: '800' }}>{sectionOf(i).name}</Text>
                  <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{sectionOf(i).about}</Text>
                </View>
              )}
              <LevelPath level={level} index={i} cards={lessons.map(given)} width={pathWidth} done={lessons.filter(finished).length} c={c} />
              {turns.filter((t) => t.level === i).map((t) => <Card key={t.kind} lesson={{ key: 'lab', name: t.name, kind: 'Your turn', about: t.about }} open={open} c={c} />)}
            </View>
          ))}
          <Text style={{ width: '100%', color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>{need === 0 ? 'Every lesson is open. A lesson is done when its quiz was taken.' : `A lesson is done with ${need === 1 ? 'one star' : need === 2 ? 'two stars' : 'three stars'} in its quiz, and then the next one opens. One star is more than a third right, two are more than two thirds, three are all. Settings, Goals changes how many are needed.`}</Text>
        </>}
        {page === 'later' && <>
          {spare.length > 0 && heading('Extra lessons', 'Your way leaves these out, because you know this already or have it in your own maths lesson. You may open any of them.')}
          {spare.map((l) => box(l.key, card(l)))}
          {older.length > 0 && heading('For later', 'These lessons are made for older learners. You may open any of them now.')}
          {older.map((l) => box(l.key, card(l)))}
        </>}
        {page === 'saved' && <View style={{ width: '100%', marginTop: 8 }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 21, lineHeight: 26, fontWeight: '800' }}>Bookmarks</Text>
          <Bookmarks c={c} open={open} most={5} />
          {journey.marks.length > 5 && <Pressable onPress={openProgress} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>All {journey.marks.length} bookmarks ›</Text></Pressable>}
        </View>}
      </Pager>
    </View>
    </Scrolled.Provider>
  );
}
