// Meet the model: before a model is trained, each of its parts is explained on its own picture, one page after the other.
// After that come the pages of Begin.js: what it will learn, where its numbers begin, and how one of them is moved.
// The pages and the picture of every lesson are in meet/index.js. Shell.js shows them in front of the training.
import { useState } from 'react';
import { Pressable, ScrollView, Text, View } from 'react-native';
import { MEET } from './meet';
import { useKept } from './useKept';
import { useWay } from './useWay';
import { useReadAloud } from './ReadAloud';
import { meetWords } from './core/pageWords';
import { wasTrained } from './core/owed';
import { useJourney } from './useJourney';

// What still stands in front of the training, once, for those who do not have the simple view: first the model is explained (`meet`),
// and then it is looked at and asked before it has learned anything (`begin`, see Begin.js). `due` names what comes next, or is null.
// Who has trained the model before does not have to go through the second part.
export function useMeeting(lesson) {
  const [met, setMet] = useKept('met', {}), [begun, setBegun] = useKept('begun', {}), { journey } = useJourney(), way = useWay(), has = !way.easy && !!MEET[lesson];
  const explained = !!met[lesson], looked = !!begun[lesson] || wasTrained(journey, lesson), mark = (set) => set((all) => ({ ...all, [lesson]: true }));
  const pass = (part) => { if (has && part === 'meet' && !explained) mark(setMet); if (has && part === 'begin' && !begun[lesson]) mark(setBegun); };
  return { has, looked, due: !has ? null : !explained ? 'meet' : !looked ? 'begin' : null, pass, done: () => { pass('meet'); pass('begin'); } };
}

// What is on the button that goes on. A long name takes the whole button, and one that would be cut is left out.
export const onward = (name) => (name.length <= 11 ? `Next: ${name} ›` : name.length <= 15 ? `${name} ›` : 'Next ›');

function Go({ title, main, onPress, label, c }) {
  return (
    <Pressable onPress={onPress} accessibilityRole="button" accessibilityLabel={label || title} style={({ pressed }) => ({ flex: main ? 1.6 : 1, minHeight: 50, borderRadius: 16, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 8, backgroundColor: main ? c.accent : c.panel, opacity: pressed ? 0.75 : 1 })}>
      <Text numberOfLines={1} style={{ color: main ? c.onAccent : c.ink, fontSize: 16, fontWeight: '800' }}>{title}</Text>
    </Pressable>
  );
}

// `room` is { wide, high }: the space for the whole screen of it. `side` puts the picture next to the words.
// The buttons stay in view, whatever the length of the words. On a small phone (`tight`) the page about the learning rate shows
// its three valleys alone, so that its words are seen without scrolling.
export function Meet({ lesson, ...given }) {
  const { pages, About } = MEET[lesson];
  return <Pages id={lesson} pages={pages} {...given} picture={(page, at, size) => <About page={page} at={at} {...size} c={given.c} />} />;
}

// Pages to go through one after the other, each { name, say, words, more }. `picture(page, at, size)` draws what stands above the
// words, and `more` of a page is a function that draws what stands below them, or beside them when there is room.
export function Pages({ id, pages, picture: draw, room, side, c, onDone, first = 0, finish = 'Start the training', skip = 'Skip to the training' }) {
  const [at, setAt] = useState(first), page = pages[at], last = at === pages.length - 1, next = pages[at + 1];
  // each page is read by itself, like the questions of a quiz
  const way = useWay(), { buttons } = useReadAloud({ text: () => meetWords(page), when: [id, at], c, grade: way.grade, hint: 'Reads this page' });
  const wide = side ? Math.floor((room.wide - 48) / 2) : room.wide - 32, high = Math.round(Math.max(150, Math.min(210, room.high * (side ? 0.6 : 0.26))));
  const below = page.more && <View style={{ marginTop: side ? 0 : 12 }}>{page.more()}</View>, picture = draw ? draw(page, at, { wide, high, tight: room.high < 700 }) : null;
  const words = (
    <View accessibilityLiveRegion="polite" style={{ marginTop: side || !draw ? 0 : 12 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 21, lineHeight: 27, fontWeight: '800' }}>{page.name}</Text>
        {buttons}
      </View>
      <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 4 }}>{page.say}</Text>
      {(page.words || []).map(([word, means]) => <Text key={word} style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}><Text style={{ color: c.ink, fontWeight: '800' }}>{word[0].toUpperCase() + word.slice(1)}</Text>: {means}.</Text>)}
    </View>
  );
  const scroll = (inside) => <ScrollView key={at} style={{ flex: 1 }} contentContainerStyle={{ paddingTop: 8, paddingBottom: 8 }}>{inside}</ScrollView>;
  return (
    <View style={{ flex: 1, width: room.wide, alignSelf: 'center', paddingHorizontal: 16 }}>
      {side ? <View style={{ flex: 1, flexDirection: 'row', gap: 16 }}><View style={{ width: wide }}>{scroll(picture || words)}</View>{scroll(picture ? words : below)}</View> : scroll(<>{picture}{words}{below}</>)}
      <View style={{ flexDirection: 'row', justifyContent: 'center' }}>
        {pages.map((p, i) => (
          <Pressable key={p.name} onPress={() => setAt(i)} accessibilityRole="button" accessibilityLabel={`Page ${i + 1} of ${pages.length}: ${p.name}`} accessibilityState={{ selected: i === at }} style={{ flex: 1, maxWidth: 36, height: 36, alignItems: 'center', justifyContent: 'center' }}>
            <View style={{ width: i === at ? 18 : 9, height: 9, borderRadius: 5, backgroundColor: i <= at ? c.accent : c.line }} />
          </Pressable>
        ))}
      </View>
      <View style={{ flexDirection: 'row', gap: 10, paddingBottom: 8 }}>
        {side && !last && <Go c={c} title={skip} onPress={onDone} />}
        {at > 0 && <Go c={c} title="‹ Back" label="Back to the page before" onPress={() => setAt(at - 1)} />}
        <Go c={c} main title={last ? finish : onward(next.name)} label={last ? finish : `Next: ${next.name}`} onPress={() => (last ? onDone() : setAt(at + 1))} />
      </View>
      {!side && <View style={{ height: 40 }}>{!last && <Pressable onPress={onDone} accessibilityRole="button" style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}><Text style={{ color: c.soft, fontSize: 15, fontWeight: '700' }}>{skip}</Text></Pressable>}</View>}
    </View>
  );
}
