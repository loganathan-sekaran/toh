// The trained models of one lesson, side by side: what each of them got in the test, which one is the best, and what to change next.
// Every training that comes to its end is tested and kept by itself. What is said comes from core/exam.js (the test), core/kept.js (the
// comparison) and core/advice.js (what may have gone wrong). `say(key, settings)` gives a setting in words: [name, value].
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { adviceOf } from './core/advice';
import { EXAM, examine, percent } from './core/exam';
import { drop, find, keep, ranked, resultOf, viewOf } from './core/kept';
import { sentences } from './core/pageWords';
import { useKept } from './useKept';
import { Button, Heading } from './ui';

// The kept models of a lesson. `settings` are those of the model in use: only models for the same task are compared with it.
export function useModels(lesson, standard, settings = standard) {
  const [all, change] = useKept('models', {}), view = viewOf(all, lesson, settings, standard);
  return {
    ...view, standard, lesson,
    // tests a model and keeps it, with the day and how its training went
    save: (sim, { settings: with_, seed, steps, shape = null }) => { const { n, ...result } = examine(lesson, sim); change((old) => keep(old, lesson, { at: new Date().toISOString().slice(0, 10), settings: with_, seed, steps, ...result, tested: n, shape }, standard)); },
    remove: (n) => change((old) => drop(old, lesson, n)),
    of: (run) => { const m = find(all, lesson, run); return m ? [...view.models, ...view.others].find((one) => one.n === m.n) : null; },
  };
}

const MARKS = { first: ['First model', 'soft'], better: ['Better', 'best'], same: ['About the same', 'soft'], worse: ['Worse', 'circles'] };
const numbers = (lesson, m) => `${percent(m.accuracy)} right, ${EXAM[lesson].error.name.toLowerCase()} ${EXAM[lesson].error.format(m.error)}`;
// How a model did, in one sentence.
function verdictOf(models, m) {
  const before = m.before && [...models.models, ...models.others].find((one) => one.n === m.before), against = before ? `the best one before it, model ${before.n} (${numbers(models.lesson, before)})` : 'the best one before it';
  return { first: 'This is the first model here. The next ones are compared with it.', better: `An improvement: it is better than ${against}.`, same: `No real improvement: it is about as good as ${against}. The difference can be chance.`, worse: `Not an improvement: it is worse than ${against}.` }[m.verdict];
}
// What is different from the standard settings, in words.
const changes = (m, standard, say) => { const off = Object.keys(standard).filter((key) => m.settings[key] !== standard[key] && say(key, m.settings)); return off.length ? off.map((key) => say(key, m.settings).join(': ')).join(', ') : 'Standard settings'; };
const adviceFor = (models, m) => adviceOf(models.lesson, { settings: m.settings, result: resultOf(m), shape: m.shape }, models.best && models.best.n !== m.n && models.best.task === m.task ? { ...resultOf(models.best), settings: models.best.settings } : null, models.models.some((one) => one.standard) ? null : models.standard);

const Badge = ({ m, c }) => {
  const [name, tone] = MARKS[m.verdict];
  return <View style={{ flexDirection: 'row', gap: 6 }}>
    {m.best && <View style={{ borderRadius: 10, backgroundColor: c.best, paddingHorizontal: 8, paddingVertical: 2 }}><Text style={{ color: c.page, fontSize: 13, lineHeight: 18, fontWeight: '800' }}>★ Best</Text></View>}
    <View style={{ borderRadius: 10, borderWidth: 1.5, borderColor: c[tone], paddingHorizontal: 8, paddingVertical: 1 }}><Text style={{ color: c[tone], fontSize: 13, lineHeight: 18, fontWeight: '800' }}>{name}</Text></View>
  </View>;
};
const Bar = ({ share, colour, c }) => <View style={{ height: 10, borderRadius: 5, backgroundColor: c.line, marginTop: 4, overflow: 'hidden' }}><View style={{ height: 10, borderRadius: 5, width: `${Math.max(1, 100 * share)}%`, backgroundColor: colour }} /></View>;
// The two numbers of a test, each under its name.
function Result({ lesson, m, c }) {
  const e = EXAM[lesson];
  return (
    <View style={{ flexDirection: 'row', gap: 12, marginTop: 6 }}>
      <View accessible style={{ flex: 1.3 }}><Text style={{ color: c.soft, fontSize: 13, lineHeight: 17 }}>Accuracy in the test</Text><Text style={{ color: c.ink, fontSize: 24, lineHeight: 30, fontWeight: '800' }}>{percent(m.accuracy)}</Text><Bar share={m.accuracy} colour={m.best ? c.best : c.accent} c={c} /></View>
      <View accessible style={{ flex: 1 }}><Text style={{ color: c.soft, fontSize: 13, lineHeight: 17 }}>{e.error.name}</Text><Text numberOfLines={1} adjustsFontSizeToFit style={{ color: c.ink, fontSize: 20, lineHeight: 30, fontWeight: '800' }}>{e.error.format(m.error)}</Text></View>
    </View>
  );
}
// A button that stands on a card.
const Soft = ({ title, onPress, c }) => <Pressable onPress={onPress} accessibilityRole="button" style={({ pressed }) => ({ minHeight: 46, borderRadius: 12, borderWidth: 2, borderColor: c.accent, backgroundColor: c.page, paddingHorizontal: 12, paddingVertical: 6, alignItems: 'center', justifyContent: 'center', opacity: pressed ? 0.75 : 1 })}><Text style={{ color: c.accent, fontSize: 15, lineHeight: 20, fontWeight: '800', textAlign: 'center' }}>{title}</Text></Pressable>;
const Say = ({ children, c, strong, soft }) => <Text style={{ color: soft ? c.soft : c.ink, fontSize: soft ? 14 : 15, lineHeight: soft ? 19 : 21, marginTop: 6, fontWeight: strong ? '700' : '400' }}>{children}</Text>;

// What to change next, each with a button that trains with that change at once.
function Advice({ models, m, say, onTry, c }) {
  const list = adviceFor(models, m);
  return (
    <View style={{ marginTop: 10 }}>
      <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 16, lineHeight: 21, fontWeight: '800' }}>{list.length ? 'What may be the reason' : 'Nothing stands out'}</Text>
      {!list.length && <Say c={c}>It learned steadily and has come to rest. To get further, change one setting at a time and compare.</Say>}
      {list.map(({ issue, why, change }) => (
        <View key={issue} style={{ borderLeftWidth: 3, borderColor: c.accent, paddingLeft: 10, marginTop: 8 }}>
          <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '700' }}>{issue}</Text>
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{why}</Text>
          {change && <View style={{ marginTop: 6 }}><Soft c={c} title={`Try ${Object.keys(change).length > 3 ? 'those settings' : Object.keys(change).map((key) => say(key, { ...m.settings, ...change })).filter(Boolean).map((words) => words.join(': ')).join(', ')}`} onPress={() => onTry({ ...m.settings, ...change }, m.seed)} /></View>}
        </View>
      ))}
    </View>
  );
}

// Right after a training: the result of the test, whether it is an improvement, and what to do next.
export function TestResult({ models, m, say, onTry, onCompare, c }) {
  const e = EXAM[models.lesson];
  return (
    <View style={{ marginHorizontal: 16, marginTop: 14, borderRadius: 16, borderWidth: 2, borderColor: m.best ? c.best : c.line, backgroundColor: c.panel, padding: 14 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}><Heading c={c}>{`Test of model ${m.n}`}</Heading><Badge m={m} c={c} /></View>
      <Result lesson={models.lesson} m={m} c={c} />
      <Say c={c}>{verdictOf(models, m)}</Say>
      <Say c={c} soft>{`Accuracy: ${e.right.toLowerCase()}. Tested on ${e.test}.`}</Say>
      <Advice models={models} m={m} say={say} onTry={onTry} c={c} />
      <View style={{ marginTop: 12 }}><Button c={c} main title={`Compare my ${models.models.length === 1 ? 'models' : `${models.models.length} models`} ›`} onPress={onCompare} /></View>
    </View>
  );
}

function Model({ models, m, now, open, onPress, say, onOpen, onTry, c }) {
  const e = EXAM[models.lesson], [sure, setSure] = useState(false), gap = m.own === null ? 0 : m.own - m.accuracy;
  return (
    <View style={{ borderRadius: 16, borderWidth: 2, borderColor: m.best ? c.best : c.line, backgroundColor: c.panel, padding: 12, marginTop: 10 }}>
      <Pressable onPress={onPress} accessibilityRole="button" accessibilityState={{ expanded: open }} accessibilityLabel={`Model ${m.n}: ${numbers(models.lesson, m)}. ${m.best ? 'The best so far' : MARKS[m.verdict][0]}. ${changes(m, models.standard, say)}`}>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}><Text style={{ color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '800' }}>{`Model ${m.n}${now ? ' · in use' : ''}`}</Text><Badge m={m} c={c} /></View>
        <Result lesson={models.lesson} m={m} c={c} />
        <Say c={c} soft>{changes(m, models.standard, say)}</Say>
      </Pressable>
      {open && <>
        <Say c={c}>{verdictOf(models, m)}</Say>
        {m.own !== null && <Say c={c}>{`On the examples it learned from: ${percent(m.own)}. ${gap > 0.06 ? 'That is clearly more than in the test, so it has learned some of them by heart (overfitting).' : m.own < 0.5 ? 'It does badly there as well, so it has not learned enough yet (underfitting).' : 'That is close to the test, so it has found a rule and not learned them by heart.'}`}</Say>}
        <Say c={c} soft>{`${e.error.name}: ${e.error.about}`}</Say>
        <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '800', marginTop: 10 }}>All its settings</Text>
        {Object.keys(models.standard).map((key) => [key, say(key, m.settings)]).filter(([, words]) => words).map(([key, [name, value]]) => <View key={key} style={{ flexDirection: 'row', gap: 10, marginTop: 3 }}><Text style={{ flex: 1, color: c.soft, fontSize: 14, lineHeight: 19 }}>{name}</Text><Text style={{ flex: 1, color: m.settings[key] === models.standard[key] ? c.ink : c.accent, fontSize: 14, lineHeight: 19, fontWeight: '700' }}>{value}</Text></View>)}
        <Say c={c} soft>{`Trained on ${m.at}, with luck number ${m.seed}.`}</Say>
        <Advice models={models} m={m} say={say} onTry={onTry} c={c} />
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
          {!now && <Button c={c} main title="Open this model" onPress={() => onOpen(m)} />}
          <Soft c={c} title={sure ? 'Yes, delete it' : 'Delete'} onPress={() => (sure ? models.remove(m.n) : setSure(true))} />
        </View>
      </>}
    </View>
  );
}

const SHOWN = 12;
// The whole comparison. `current` is the model in use: { sim, run: { settings, seed, steps }, started, shape }.
export function Models({ models, current, say, onOpen, onTry, c }) {
  const { lesson } = models, e = EXAM[lesson], [open, setOpen] = useState(null), [all, setAll] = useState(false), [more, setMore] = useState([]), now = current.started ? models.of(current.run) : null;
  const list = ranked(lesson, models.models), last = models.models.slice(-SHOWN), shown = all ? list : list.slice(0, 8);
  const again = () => { const seed = 1 + Math.floor(Math.random() * 1e6), r = examine(lesson, current.sim, seed); setMore((old) => [{ id: `${current.run.seed}-${seed}`, run: JSON.stringify(current.run), ...r }, ...old].slice(0, 5)); };
  const tests = more.filter((r) => r.run === JSON.stringify(current.run));
  return (
    <View style={{ paddingHorizontal: 16, paddingTop: 14 }}>
      <Heading c={c}>{list.length ? 'Which model is the best?' : 'No model yet'}</Heading>
      <Say c={c}>{list.length ? `${models.best ? `Model ${models.best.n} is the best so far: ${numbers(lesson, models.best)}.` : ''} ${list.length === 1 ? 'Train another one with other settings, and compare.' : ''}` : 'Every model that is trained to its end is tested and kept here, with its settings. Then you can compare them.'}</Say>
      <Say c={c} soft>{`The test: ${e.test}. ${e.by === 'error' ? `The ${e.error.name.toLowerCase()} decides, and lower is better.` : 'The accuracy decides, and higher is better.'} Accuracy means: ${e.right.toLowerCase()}.`}</Say>
      {last.length > 1 && (
        <View accessible accessibilityLabel={`The accuracy of your last ${last.length} models, in the order of their training`} style={{ marginTop: 12 }}>
          <View style={{ height: 96, flexDirection: 'row', alignItems: 'flex-end', gap: 6, borderBottomWidth: 2, borderColor: c.soft }}>
            {last.map((m) => <View key={m.n} style={{ flex: 1, maxWidth: 44, alignItems: 'center', justifyContent: 'flex-end', height: 94 }}><Text numberOfLines={1} style={{ color: c.ink, fontSize: 11, lineHeight: 14, fontWeight: '700' }}>{Math.round(100 * m.accuracy)}</Text><View style={{ width: '100%', height: Math.max(3, 78 * m.accuracy), borderTopLeftRadius: 5, borderTopRightRadius: 5, backgroundColor: m.best ? c.best : m.verdict === 'worse' ? c.circles : c.accent }} /></View>)}
          </View>
          <View style={{ flexDirection: 'row', gap: 6 }}>{last.map((m) => <Text key={m.n} numberOfLines={1} style={{ flex: 1, maxWidth: 44, textAlign: 'center', color: m.best ? c.best : c.soft, fontSize: 12, lineHeight: 17, fontWeight: '800' }}>{m.best ? '★' : m.n}</Text>)}</View>
          <Text style={{ color: c.soft, fontSize: 13, lineHeight: 18 }}>Accuracy in percent, in the order of training</Text>
        </View>
      )}
      {current.started && !now && <View style={{ marginTop: 12 }}><Button c={c} title={`Test and keep the model as it is now`} onPress={() => models.save(current.sim, { ...current.run, shape: current.shape })} /></View>}
      {current.started && e.fresh && (
        <View style={{ marginTop: 12 }}>
          <Button c={c} title={`Test ${now ? `model ${now.n}` : 'the model in use'} on other new data`} onPress={again} />
          {tests.map((r, i) => <Say key={r.id} c={c}>{`${i === 0 ? 'This test' : 'An earlier one'}: ${numbers(lesson, r)}.`}</Say>)}
          {tests.length > 0 && <Say c={c} soft>Each tap draws another test of the same kind. A model that is really good does well in all of them.</Say>}
        </View>
      )}
      {shown.map((m) => <Model key={m.n} models={models} m={m} now={!!now && now.n === m.n} open={open === m.n} onPress={() => setOpen(open === m.n ? null : m.n)} say={say} onOpen={onOpen} onTry={onTry} c={c} />)}
      {list.length > shown.length && <View style={{ marginTop: 10 }}><Button c={c} title={`Show all ${list.length}`} onPress={() => setAll(true)} /></View>}
      {models.others.length > 0 && <Say c={c} soft>{`${models.others.length} more ${models.others.length === 1 ? 'model was' : 'models were'} trained for another task. They show when you train for that task again.`}</Say>}
    </View>
  );
}
export const modelWords = (models) => sentences(models.models.length ? 'Which model is the best?' : 'No model yet', models.best && `Model ${models.best.n}: ${numbers(models.lesson, models.best)}`, `The test: ${EXAM[models.lesson].test}`, ranked(models.lesson, models.models).slice(0, 5).map((m) => `Model ${m.n}: ${numbers(models.lesson, m)}. ${m.best ? 'The best so far' : MARKS[m.verdict][0]}`));

// While a kept model is trained again.
export const Fetching = ({ share, c }) => <View accessibilityLiveRegion="polite" style={{ paddingHorizontal: 16, paddingTop: 12 }}><Text style={{ color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '700' }}>{`Getting the model back: ${Math.round(100 * share)}%. It is trained again in the same way.`}</Text><Bar share={share} colour={c.accent} c={c} /></View>;
