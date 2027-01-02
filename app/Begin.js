// A model before its training and after it. Before: what it will learn, a few questions that it cannot answer yet, where its
// numbers begin, and how one of them is moved, with the real sum. After: the same questions once more, side by side with the old
// answers. And in its settings: how well the standard ones did, whether the learner's own do better, and the way back to the
// standard. What is said and shown comes from core/begin.js and core/tune.js.
import { useMemo, useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { beginning, counted, sideBySide } from './core/begin';
import { sentences } from './core/pageWords';
import { EXAM, percent } from './core/exam';
import { TUNE, same, told } from './core/tune';
import { Pages } from './Meet';
import { Pixels } from './Plot';
import { Button, Heading } from './ui';

const mark = (right) => (right === null ? '' : right ? '✓ ' : '✕ '), tone = (right, c) => (right === null ? c.soft : right ? c.best : c.circles);
const Line = ({ name, text, colour, c, bold }) => (
  <View style={{ flexDirection: 'row', gap: 8, marginTop: 2 }}>
    <Text style={{ width: 92, color: c.soft, fontSize: 14, lineHeight: 20 }}>{name}</Text>
    <Text style={{ flex: 1, color: colour || c.ink, fontSize: 15, lineHeight: 20, fontWeight: bold ? '800' : '600' }}>{text}</Text>
  </View>
);

// One question with its answers. `lines` are [name, text, right], and `right` is left out for the right answer itself.
function Question({ row, lines, c }) {
  return (
    <View accessible accessibilityLabel={sentences(row.ask, lines.map(([name, text, right]) => `${name}: ${text}${right === false ? ', wrong' : right ? ', right' : ''}`))} style={{ flexDirection: 'row', gap: 12, borderRadius: 14, backgroundColor: c.panel, padding: 12, marginTop: 8 }}>
      {row.pixels && <Pixels values={row.pixels} size={56} />}
      <View style={{ flex: 1 }}>
        <Text style={{ color: c.ink, fontSize: 16, lineHeight: 21, fontWeight: '700' }}>{row.ask}</Text>
        {lines.map(([name, text, right]) => <Line key={name} c={c} name={name} text={`${right === undefined ? '' : mark(right)}${text}`} colour={right === undefined ? undefined : tone(right, c)} bold={right !== undefined} />)}
      </View>
    </View>
  );
}

function Ask({ rows, button, c }) {
  const [asked, setAsked] = useState(false), { right, of } = counted(rows);
  return (
    <View>
      {!asked && <Button c={c} main title={button} onPress={() => setAsked(true)} />}
      {asked && <Text accessibilityLiveRegion="polite" style={{ color: c.ink, fontSize: 16, lineHeight: 22, fontWeight: '800', marginTop: 4 }}>{right === 0 ? `None of ${of} is right. That is what the training is for.` : `${right} of ${of} right, by luck. After the training you see them again.`}</Text>}
      {rows.map((row) => <Question key={row.ask + row.truth + row.says} row={row} c={c} lines={asked ? [['It says', row.says, row.right], ['Should be', row.truth]] : []} />)}
    </View>
  );
}

const write = (v) => (Math.abs(v) < 5e-4 ? '0' : v.toFixed(2));
function Numbers({ name, list, c }) {
  return (
    <View style={{ marginBottom: 12 }}>
      <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>{name}</Text>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginTop: 4 }}>
        {list.map((v, i) => <View key={i} style={{ borderRadius: 10, backgroundColor: c.panel, paddingHorizontal: 10, paddingVertical: 6 }}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{write(v)}</Text></View>)}
      </View>
    </View>
  );
}
const Sum = ({ lines, c }) => (
  <View style={{ borderRadius: 14, backgroundColor: c.panel, padding: 12 }}>
    <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19, fontWeight: '700' }}>The real first correction of one number</Text>
    {lines.map(([name, text], i) => <View key={name} style={{ marginTop: 8 }}><Text style={{ color: c.soft, fontSize: 14 }}>{name}</Text><Text style={{ color: i === lines.length - 1 ? c.accent : c.ink, fontSize: 17, lineHeight: 23, fontWeight: '800' }}>{text}</Text></View>)}
  </View>
);

// The digits always begin in the same way. In the other lessons the learner can ask for another start.
const again = (lesson) => `To start again brings back exactly these numbers.${lesson === 'digits' ? '' : ' New luck, or a new random start, draws others.'}`;
// The pages in front of the first training, drawn like those that explain the model.
export function Begin({ lesson, c, ...given }) {
  const pages = useMemo(() => {
    const b = beginning(lesson), { numbers, sum } = b;
    return [
      { name: 'What it will learn', say: `${b.task} ${b.learns}`, more: () => <Ask rows={b.asked} button={b.button} c={c} /> },
      { name: 'Where it starts', say: b.start, more: () => numbers && <>
        <Numbers c={c} name={numbers.name || (numbers.weights.length > 3 ? 'The first of its weights' : numbers.weights.length > 1 ? 'The weights' : 'The weight')} list={numbers.weights} />
        {numbers.biases && <Numbers c={c} name={numbers.biases.length > 1 ? 'The first of its biases' : 'The bias'} list={numbers.biases} />}
        {numbers.weights.some((v) => v !== 0) && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>{again(lesson)}</Text>}
      </> },
      { name: 'How it changes', say: b.change, more: () => sum && <Sum lines={sum} c={c} /> },
    ];
  }, [lesson, c]);
  return <Pages id={`begin ${lesson}`} pages={pages} c={c} {...given} />;
}

// After the training: the same questions, with the answers from before and from now. `measure` is [name, before, now].
export function BeforeAfter({ lesson, settings, seed, sim, measure, onTune, c }) {
  const rows = useMemo(() => sideBySide(lesson, settings, seed, sim), [sim]), now = counted(rows);
  return (
    <View style={{ paddingHorizontal: 16, paddingTop: 14 }}>
      <Heading c={c}>What the training changed</Heading>
      <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, marginTop: 2 }}>{`${now.right} of ${now.of} right now. Before the training it was ${counted(rows.map((r) => ({ right: r.was }))).right}.`}</Text>
      {measure && <Line c={c} name="Its score" text={`${measure[1]} before, ${measure[2]} now (${measure[0].toLowerCase()})`} />}
      {rows.map((row) => <Question key={row.ask + row.truth} row={row} c={c} lines={[['Before', row.before, row.was], ['Now', row.now, row.right], ['Should be', row.truth]]} />)}
      <View style={{ marginTop: 10 }}><Button c={c} title={TUNE[lesson].room ? 'Can you do better? Change its settings ›' : 'Change its settings ›'} onPress={onTune} /></View>
    </View>
  );
}

// At the top of the settings: what there is to beat, and how the best model so far did. `models` are the kept ones, see Models.js.
const reached = ({ lesson, models, best }) => { const first = models.find((m) => m.standard), words = (m) => `${percent(m.accuracy)} right, ${EXAM[lesson].error.format(m.error)}`; return { first: first ? words(first) : 'not trained yet', best: best && !best.standard ? `model ${best.n}: ${words(best)}` : null }; };
export function TuneCard({ models, names, onCompare, c }) {
  const [hint, show] = useState(false), { room, hint: text } = TUNE[models.lesson], { task, keep } = told(models.lesson, names), { first, best } = reached(models);
  return (
    <View style={{ borderRadius: 16, borderWidth: 2, borderColor: best ? c.best : c.line, backgroundColor: c.panel, padding: 14, marginBottom: 18 }}>
      <Heading c={c}>{room ? 'Can you do better?' : 'What do the settings do?'}</Heading>
      <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, marginTop: 2 }}>{task}{keep ? ` ${keep}` : ''}</Text>
      <View style={{ marginTop: 6 }}><Line c={c} name="Standard" text={first} bold />{best && <Line c={c} name="Your best" text={best} colour={c.best} bold />}</View>
      {room && (hint ? <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, marginTop: 8 }}>{text}</Text>
        : <Pressable onPress={() => show(true)} accessibilityRole="button" style={{ minHeight: 44, justifyContent: 'center', alignSelf: 'flex-start' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '800' }}>Give me a hint</Text></Pressable>)}
      {models.models.length > 0 && <View style={{ marginTop: 8 }}><Button c={c} main title={`Compare my ${models.models.length === 1 ? 'model' : `${models.models.length} models`} ›`} onPress={onCompare} /></View>}
    </View>
  );
}
export const tuneWords = (models, names) => { const { task, keep } = told(models.lesson, names), { first, best } = reached(models); return sentences(TUNE[models.lesson].room ? 'Can you do better?' : 'What do the settings do?', task, keep, `Standard: ${first}`, best && `Your best: ${best}`); };

// Below a setting that was moved: what it stands at otherwise. And the button that puts all of them back.
export const Usual = ({ now, usual, text, c }) => (now === usual ? null : <Text style={{ color: c.accent, fontSize: 14, lineHeight: 20, fontWeight: '700' }}>Changed. The standard is {text}.</Text>);
export const Reset = ({ draft, standard, onPress, c }) => (same(draft, standard) ? <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>These are the standard settings.</Text>
  : <View style={{ marginTop: 10 }}><Button c={c} title="Back to the standard settings" onPress={onPress} /></View>);
