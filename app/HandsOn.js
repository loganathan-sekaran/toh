// The hands-on labs: a table to clean, a line to move, a learning rate to set, pairs to join, something
// to build from parts, sentences to label for a model, and a mix of examples to choose (see core/handsOn.js).
// Nothing is picked from answers here. The learner does something, sees what comes of it, and is scored
// by the result. Each calls `onDone(score, notes, said)` when the learner says that it is finished.
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { GOAL, HEIGHTS, RATES, START, TILTS, balanceScore, buildScore, cleaned, columnWidths, descend, fitError, fixScore, heightOf, isNumeric, lineRight, pairsScore, replyOf, shownValue, teachScore, tiltOf, tuneScore, verdictOf } from './core/handsOn';
import { shuffled } from './core/labs';
import { Button, Field, Slider } from './ui';
import { useWork } from './useWork';

// ---- A table to clean. Tap a value, then write the right one or remove the row.
function FixLab({ lab, c, onDone, work }) {
  const { acts } = work.now, [picked, setPicked] = useState(null); // picked: { row, col }
  const [writing, setWriting] = useState(null); // the value being written, or null
  const rows = cleaned(lab, acts), widths = columnWidths(lab);
  const act = (what) => { const next = { ...acts }; if (what === null) delete next[picked.row]; else next[picked.row] = what; work.put({ acts: next }); setPicked(null); setWriting(null); };
  const pick = (cell) => { setPicked(cell); setWriting(null); };
  // What was written takes the place of the value. The same as before is no change at all.
  const save = () => { const value = writing.trim(); act(value === lab.cards[picked.row].cells[picked.col] ? null : { act: 'fix', col: picked.col, value }); };
  const place = picked && `Row ${picked.row + 1}, ${lab.columns[picked.col]}`, first = picked && shownValue(lab.cards[picked.row], picked.col, lab.cards[picked.row].cells[picked.col]);
  const finish = () => {
    const score = fixScore(lab, acts), model = lab.model;
    // what a model learns from the table, before and after: a line through two of its columns
    const before = model ? fitError(cleaned(lab, {}), model.x, model.y, model.truth) : null, after = model ? fitError(rows, model.x, model.y, model.truth) : null;
    const said = model && before !== null && after !== null ? `A line fitted to the table as it was is off by ${Math.round(before)} ${model.unit} on average. Fitted to your table, it is off by ${Math.round(after)} ${model.unit}.` : null;
    onDone({ right: score.right, of: score.of }, score.notes, said);
  };
  const done = Object.keys(acts).length;
  return (
    <View>
      {/* everything that has to be known to put the table right: the result brings nothing new */}
      {!!lab.facts && (
        <View style={{ borderRadius: 12, backgroundColor: c.panel, paddingHorizontal: 12, paddingVertical: 8, marginTop: 8 }}>
          <Text accessibilityRole="header" style={{ color: c.ink, fontSize: 14, lineHeight: 20, fontWeight: '800' }}>Good to know</Text>
          {lab.facts.map((fact) => <Text key={fact} style={{ color: c.ink, fontSize: 14, lineHeight: 20 }}>•  {fact}</Text>)}
        </View>
      )}
      {/* a value is written above the table, where the keyboard does not cover it */}
      {writing !== null && (
        <View style={{ borderRadius: 14, borderWidth: 2, borderColor: c.accent, padding: 12, marginTop: 8 }}>
          <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '800' }}>{place}: what should it be? It was {first}.</Text>
          <Field c={c} value={writing} onChange={setWriting} onSubmit={save} label={`New value for ${place}`} placeholder="Write the right value" max={24} autoFocus keyboardType={isNumeric(lab, picked.col) ? 'numeric' : 'default'} />
          <View style={{ flexDirection: 'row', gap: 8, marginTop: 8 }}>
            <Button c={c} main grow title="Save" onPress={save} />
            <Button c={c} grow title="Cancel" onPress={() => setWriting(null)} />
          </View>
        </View>
      )}
      <View style={{ borderRadius: 12, borderWidth: 1.5, borderColor: c.line, padding: 6, marginTop: 8 }}>
        <View style={{ flexDirection: 'row', paddingVertical: 5, paddingHorizontal: 4 }}>
          <Text style={{ width: 24, color: c.soft, fontSize: 13, fontWeight: '800' }}>#</Text>
          {lab.columns.map((name, k) => <Text key={k} style={{ flex: widths[k], color: c.soft, fontSize: 13, lineHeight: 17, fontWeight: '800', paddingRight: 4 }}>{name}</Text>)}
        </View>
        {rows.map((row, r) => (
          <View key={r} style={{ flexDirection: 'row', alignItems: 'center', borderRadius: 8, paddingHorizontal: 4, opacity: row.gone ? 0.4 : 1, backgroundColor: picked && picked.row === r ? c.panel : 'transparent' }}>
            <Text style={{ width: 24, color: c.soft, fontSize: 13, fontWeight: '800' }}>{row.gone ? '✕' : r + 1}</Text>
            {row.cells.map((cell, k) => {
              const on = !!picked && picked.row === r && picked.col === k, marked = row.changed === k;
              return (
                <Pressable key={k} onPress={() => pick(on ? null : { row: r, col: k })} accessibilityRole="button" accessibilityState={{ selected: on }} accessibilityLabel={`Row ${r + 1}, ${lab.columns[k]}: ${cell === '' ? 'empty' : shownValue(lab.cards[r], k, cell).replace('␣', ' ')}${row.gone ? ', row removed' : marked ? ', corrected' : ''}`}
                  style={{ flex: widths[k], minHeight: 36, justifyContent: 'center', paddingRight: 4, borderRadius: 6, borderWidth: on ? 2 : 0, borderColor: c.accent, backgroundColor: marked ? c.pop : 'transparent' }}>
                  <Text style={{ color: marked ? c.onPop : c.ink, fontSize: 13, lineHeight: 17, fontWeight: marked ? '800' : '500', textDecorationLine: row.gone ? 'line-through' : 'none' }}>{shownValue(lab.cards[r], k, cell)}</Text>
                </Pressable>
              );
            })}
          </View>
        ))}
      </View>
      {picked && writing === null ? (
        <View style={{ borderRadius: 14, borderWidth: 1.5, borderColor: c.line, padding: 12, marginTop: 10, gap: 8 }}>
          <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '800' }}>{place}: {first}</Text>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
            <Button c={c} title="Correct this value" onPress={() => setWriting(rows[picked.row].cells[picked.col])} />
            <Button c={c} title="Remove the row" onPress={() => act({ act: 'remove' })} />
            {!!acts[picked.row] && <Button c={c} title={acts[picked.row].act === 'remove' ? 'Bring the row back' : 'Put the old value back'} onPress={() => act(null)} />}
          </View>
        </View>
      ) : <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>Tap a value that looks wrong. If nobody can know the true value, remove the row. Changing a row that is fine costs a point. {done === 0 ? 'Nothing changed yet.' : `${done} ${done === 1 ? 'row' : 'rows'} changed.`}</Text>}
      <View style={{ marginTop: 12 }}><Button c={c} main title="The table is clean: train on it" onPress={finish} /></View>
    </View>
  );
}

// ---- A line to move between two groups of dots.
function LineLab({ lab, c, width, onDone, work }) {
  const { tilt, height } = work.now, setTilt = (v) => work.put({ tilt: v }, 'tilt'), setHeight = (v) => work.put({ height: v }, 'height'), [tried, setTried] = useState(false); // the steps of the two sliders
  const side = Math.min(width - 32, 250), // small enough that both sliders are in view with it
     angle = tiltOf(tilt), level = heightOf(height), right = lineRight(lab.train, angle, level);
  const dot = (d, k, test) => (
    <View key={`${test ? 't' : 'd'}${k}`} style={{ position: 'absolute', left: d.x * side - 8, top: (1 - d.y) * side - 8, width: 16, height: 16, borderRadius: d.group ? 8 : 3, backgroundColor: test ? 'transparent' : d.group ? c.pop : c.accent, borderWidth: test ? 3 : 1, borderColor: test ? (d.group ? c.pop : c.accent) : c.ink }} />
  );
  const finish = () => {
    setTried(true);
    const got = lineRight(lab.test, angle, level);
    onDone({ right: got, of: lab.test.length }, [], `Your line had ${right} of ${lab.train.length} of the dots it was set on at the right side, and ${got} of ${lab.test.length} of the new ones.`);
  };
  return (
    <View>
      <View style={{ flexDirection: 'row', gap: 14, marginTop: 8 }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}><View style={{ width: 14, height: 14, borderRadius: 7, backgroundColor: c.pop, borderWidth: 1, borderColor: c.ink }} /><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{lab.groups[1]}</Text></View>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}><View style={{ width: 14, height: 14, borderRadius: 3, backgroundColor: c.accent, borderWidth: 1, borderColor: c.ink }} /><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{lab.groups[0]}</Text></View>
      </View>
      <View accessible accessibilityRole="image" accessibilityLabel={`${lab.train.length} dots of two groups, and a line. ${right} of them are on the right side of the line.`} style={{ width: side, height: side, alignSelf: 'center', borderRadius: 12, borderWidth: 1.5, borderColor: c.line, backgroundColor: c.panel, overflow: 'hidden', marginTop: 8 }}>
        {lab.train.map((d, k) => dot(d, k, false))}
        {tried && lab.test.map((d, k) => dot(d, k, true))}
        <View pointerEvents="none" style={{ position: 'absolute', left: -side * 0.5, top: (1 - level) * side - 2, width: side * 2, height: 4, backgroundColor: c.ink, transform: [{ rotate: `${-angle}deg` }] }} />
      </View>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', width: side, alignSelf: 'center' }}>
        <Text style={{ color: c.soft, fontSize: 13 }}>{lab.axes[0]} →</Text><Text style={{ color: c.soft, fontSize: 13 }}>↑ {lab.axes[1]}</Text>
      </View>
      <Text testID="line-right" style={{ color: right === lab.train.length ? c.best : c.ink, fontSize: 16, fontWeight: '800', textAlign: 'center', marginTop: 6 }}>{right} of {lab.train.length} dots are on the right side</Text>
      <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700', marginTop: 4 }}>Tilt</Text>
      <Slider c={c} label="Tilt of the line" text={`${angle} degrees`} count={TILTS} value={tilt} onChange={setTilt} />
      <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>Height</Text>
      <Slider c={c} label="Height of the line" text={`${Math.round(level * 100)} percent`} count={HEIGHTS} value={height} onChange={setHeight} />
      <View style={{ marginTop: 8 }}><Button c={c} main title="Try it on new dots" onPress={finish} /></View>
    </View>
  );
}

// ---- A learning rate to set.
function TuneLab({ c, onDone, work }) {
  const { step } = work.now, setStep = (v) => work.put({ step: v }, 'step'), rate = RATES[step], losses = descend(rate), what = verdictOf(losses), last = losses[losses.length - 1];
  const tall = (v) => Math.max(2, Math.min(100, 100 * Math.log10(1 + v * 100) / Math.log10(1 + 9 * 100))); // the first loss, 9, fills the chart
  const finish = () => onDone(tuneScore(losses), [], what.kind === 'explodes' ? `With a rate of ${rate} the loss grew with every step: the steps were too large.` : what.reached ? `With a rate of ${rate} the loss was under ${GOAL} after ${what.reached} ${what.reached === 1 ? 'step' : 'steps'}.` : `With a rate of ${rate} the loss was still ${last.toFixed(2)} after 20 steps.`);
  return (
    <View>
      <View accessible accessibilityRole="image" accessibilityLabel={`The loss after each of 20 steps. After the last step it is ${last > 999 ? 'huge' : last.toFixed(3)}.`} style={{ height: 120, flexDirection: 'row', alignItems: 'flex-end', gap: 3, borderRadius: 12, borderWidth: 1.5, borderColor: c.line, backgroundColor: c.panel, padding: 8, marginTop: 10 }}>
        {losses.map((v, k) => <View key={k} style={{ flex: 1, height: `${tall(v)}%`, borderRadius: 3, backgroundColor: v < GOAL ? c.best : v > 9 ? c.circles : c.accent }} />)}
      </View>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}><Text style={{ color: c.soft, fontSize: 13 }}>step 1</Text><Text style={{ color: c.soft, fontSize: 13 }}>step 20</Text></View>
      <Text testID="tune-last" style={{ color: last < GOAL ? c.best : c.ink, fontSize: 16, fontWeight: '800', textAlign: 'center', marginTop: 6 }}>Loss after 20 steps: {last > 999 ? 'more than 999' : last.toFixed(3)}</Text>
      <Slider c={c} label="Learning rate" text={String(rate)} count={RATES.length} value={step} onChange={setStep} />
      <Text style={{ color: c.ink, fontSize: 15, fontWeight: '700', textAlign: 'center' }}>Learning rate: {rate}</Text>
      <View style={{ marginTop: 10 }}><Button c={c} main title="Train with this rate" onPress={finish} /></View>
    </View>
  );
}

// ---- Things that belong together. Tap one on the left, then its partner on the right.
function PairsLab({ lab, c, onDone, seed, work }) {
  const order = shuffled(lab.pairs.map((_, k) => k), seed + 5);
  const { joined, misses } = work.now, [picked, setPicked] = useState(null), [last, setLast] = useState(null);
  const join = (right) => {
    if (picked === null) return;
    if (right === picked) {
      const all = [...joined, picked];
      work.put({ joined: all }); setLast({ ok: true, k: picked }); setPicked(null);
      if (all.length === lab.pairs.length) onDone(pairsScore(lab.pairs.length, misses), [...new Set(misses)].map((k) => ({ row: k, ok: false, text: `${lab.pairs[k].left}: ${lab.pairs[k].right.toLowerCase()}. ${lab.pairs[k].why}` })), null);
    } else { work.put({ misses: [...misses, picked] }); setLast({ ok: false, k: picked }); }
  };
  const box = (on, done) => ({ minHeight: 52, borderRadius: 12, borderWidth: 2, borderColor: done ? c.best : on ? c.accent : c.line, backgroundColor: done || on ? c.panel : 'transparent', paddingHorizontal: 8, paddingVertical: 6, justifyContent: 'center', opacity: done ? 0.6 : 1 });
  return (
    <View>
      <View style={{ flexDirection: 'row', gap: 10, marginTop: 10 }}>
        <View style={{ flex: 2, gap: 8 }}>
          {lab.pairs.map((pair, k) => { const done = joined.includes(k); return (
            <Pressable key={k} onPress={() => setPicked(picked === k ? null : k)} disabled={done} accessibilityRole="button" accessibilityState={{ selected: picked === k, disabled: done }} accessibilityLabel={`${pair.left}${done ? ', joined' : ''}`} style={box(picked === k, done)}>
              <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '800' }}>{done ? '✓ ' : ''}{pair.left}</Text>
            </Pressable>); })}
        </View>
        <View style={{ flex: 3, gap: 8 }}>
          {order.map((k) => { const done = joined.includes(k); return (
            <Pressable key={k} onPress={() => join(k)} disabled={done || picked === null} accessibilityRole="button" accessibilityState={{ disabled: done || picked === null }} accessibilityLabel={`${lab.pairs[k].right}${done ? ', joined' : ''}`} style={box(false, done)}>
              <Text style={{ color: c.ink, fontSize: 14, lineHeight: 19, fontWeight: '600' }}>{lab.pairs[k].right}</Text>
            </Pressable>); })}
        </View>
      </View>
      <Text accessibilityLiveRegion="polite" style={{ color: last && !last.ok ? c.circles : c.soft, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 10 }}>
        {last ? (last.ok ? `✓ ${lab.pairs[last.k].why}` : `✕ That is not what ${lab.pairs[last.k].left.replace(/^A /, 'a ')} does. Try another.`) : 'Tap one on the left, then its partner on the right. A pair counts when it is right at the first try.'} {joined.length} of {lab.pairs.length} joined.
      </Text>
    </View>
  );
}

// ---- Something to put together from parts.
function BuildLab({ lab, c, onDone, work }) {
  const { chosen } = work.now;
  const toggle = (k) => work.put({ chosen: chosen.includes(k) ? chosen.filter((n) => n !== k) : chosen.length < lab.slots ? [...chosen, k] : chosen });
  const finish = () => { const score = buildScore(lab, chosen); onDone({ right: score.right, of: score.of }, score.notes, `What came back: "${replyOf(lab, score.right)}"`); };
  return (
    <View>
      <View accessible accessibilityLabel={`What you have put together: ${chosen.length ? chosen.map((k) => lab.parts[k].text).join(', ') : 'nothing yet'}`} style={{ minHeight: 76, borderRadius: 14, borderWidth: 1.5, borderColor: c.line, backgroundColor: c.panel, padding: 12, marginTop: 10 }}>
        <Text style={{ color: c.soft, fontSize: 13, fontWeight: '700' }}>{chosen.length} of {lab.slots} parts</Text>
        <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, fontWeight: '700', marginTop: 2 }}>{chosen.length ? `${chosen.map((k) => lab.parts[k].text).join(' ')}.` : 'Tap the parts below to put them together.'}</Text>
      </View>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
        {lab.parts.map((part, k) => { const on = chosen.includes(k); return (
          <Pressable key={k} onPress={() => toggle(k)} accessibilityRole="checkbox" accessibilityState={{ checked: on }} accessibilityLabel={part.text}
            style={{ maxWidth: '100%', minHeight: 44, borderRadius: 22, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: on ? c.accent : 'transparent', paddingHorizontal: 14, paddingVertical: 8, justifyContent: 'center' }}>
            <Text style={{ color: on ? c.onAccent : c.ink, fontSize: 15, lineHeight: 20, fontWeight: '700' }}>{part.text}</Text>
          </Pressable>); })}
      </View>
      <View style={{ marginTop: 12 }}><Button c={c} main disabled={chosen.length < lab.slots} title={chosen.length < lab.slots ? `Choose ${lab.slots - chosen.length} more` : 'Send it'} onPress={finish} /></View>
    </View>
  );
}

// ---- Sentences to label. Then a small model learns from the labels, and is tried on new sentences.
function TeachLab({ lab, c, onDone, work }) {
  const { given } = work.now, labelled = lab.items.filter((_, k) => given[k] !== undefined).length;
  const set = (k, label) => { const next = { ...given }; if (next[k] === label) delete next[k]; else next[k] = label; work.put({ given: next }); };
  const finish = () => { const score = teachScore(lab, given); onDone({ right: score.right, of: score.of }, score.notes, `You labelled ${score.labelled} of ${lab.items.length} as they are. The model you taught got ${score.right} of ${score.of} new ones right.`); };
  return (
    <View>
      <View style={{ gap: 8, marginTop: 10 }}>
        {lab.items.map((item, k) => (
          <View key={k} style={{ borderRadius: 12, borderWidth: 1.5, borderColor: given[k] === undefined ? c.line : c.accent, backgroundColor: c.panel, padding: 10, gap: 6 }}>
            <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21 }}>{item.text}</Text>
            <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', gap: 8 }}>
              {lab.groups.map((name, label) => { const on = given[k] === label; return (
                <Pressable key={label} onPress={() => set(k, label)} accessibilityRole="radio" accessibilityState={{ checked: on }} accessibilityLabel={`${name}: ${item.text}`}
                  style={{ flex: 1, minHeight: 40, borderRadius: 20, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: on ? c.accent : 'transparent', alignItems: 'center', justifyContent: 'center' }}>
                  <Text style={{ color: on ? c.onAccent : c.ink, fontSize: 14, fontWeight: '800' }}>{name}</Text>
                </Pressable>); })}
            </View>
          </View>
        ))}
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>{labelled} of {lab.items.length} labelled. What has no label teaches nothing.</Text>
      <View style={{ marginTop: 8 }}><Button c={c} main disabled={labelled === 0} title="Teach the model with these labels" onPress={finish} /></View>
    </View>
  );
}

// ---- Ten examples to take from two groups of people.
function BalanceLab({ lab, c, onDone, work }) {
  const { fromB } = work.now, setFromB = (v) => work.put({ fromB: v }, 'mix'), score = balanceScore(lab, fromB), bar = (name, got) => (
    <View key={name} style={{ marginTop: 8 }}>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}><Text style={{ color: c.ink, fontSize: 15, fontWeight: '700' }}>{name}</Text><Text style={{ color: got >= 8 ? c.best : c.circles, fontSize: 15, fontWeight: '800' }}>{got} of {score.of} right</Text></View>
      <View style={{ height: 14, borderRadius: 7, backgroundColor: c.line, overflow: 'hidden', marginTop: 3 }}><View style={{ width: `${(100 * got) / score.of}%`, height: 14, backgroundColor: got >= 8 ? c.best : c.circles }} /></View>
    </View>
  );
  const finish = () => onDone({ right: score.right, of: score.of }, [], `With ${lab.budget - fromB} recordings of ${lab.names[0].toLowerCase()} and ${fromB} of ${lab.names[1].toLowerCase()}, the model got ${score.a} of ${score.of} right for the one and ${score.b} of ${score.of} for the other. A model is as fair as it is to the group it serves worst.`);
  return (
    <View>
      <View style={{ borderRadius: 14, borderWidth: 1.5, borderColor: c.line, backgroundColor: c.panel, padding: 12, marginTop: 10 }}>
        <Text testID="balance-mix" style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{lab.budget - fromB} from {lab.names[0]}, {fromB} from {lab.names[1]}</Text>
        <Slider c={c} label={`Recordings from ${lab.names[1]}`} text={`${fromB} of ${lab.budget}`} count={lab.budget + 1} value={fromB} onChange={setFromB} />
        <Text style={{ color: c.soft, fontSize: 14, fontWeight: '700' }}>How the model does, tried on new speakers:</Text>
        {bar(lab.names[0], score.a)}
        {bar(lab.names[1], score.b)}
      </View>
      <View style={{ marginTop: 12 }}><Button c={c} main title="Train it with this mix" onPress={finish} /></View>
    </View>
  );
}

const KINDS = { fix: FixLab, line: LineLab, tune: TuneLab, pairs: PairsLab, build: BuildLab, teach: TeachLab, balance: BalanceLab };
// How each kind of work begins.
const FIRST = { fix: { acts: {} }, line: { tilt: START.tilt, height: START.height }, tune: { step: 1 }, pairs: { joined: [], misses: [] }, build: { chosen: [] }, teach: { given: {} }, balance: { fromB: 0 } };
// A step back, a step forward, and back to how it was at first. Beginning again can be taken back too.
function WorkBar({ work, c }) {
  const item = (title, sign, on, go) => (
    <Pressable key={title} onPress={go} disabled={!on} accessibilityRole="button" accessibilityLabel={title} accessibilityState={{ disabled: !on }}
      style={({ pressed }) => ({ flexDirection: 'row', alignItems: 'center', gap: 5, minHeight: 44, paddingHorizontal: 12, borderRadius: 22, backgroundColor: c.panel, opacity: on ? (pressed ? 0.7 : 1) : 0.4 })}>
      <Text style={{ color: c.accent, fontSize: 17, fontWeight: '800' }}>{sign}</Text><Text style={{ color: c.ink, fontSize: 14, fontWeight: '700' }}>{title}</Text>
    </Pressable>
  );
  return <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 8 }}>{item('Undo', '↶', work.canUndo, work.undo)}{item('Redo', '↷', work.canRedo, work.redo)}{item('Start over', '⟲', work.changed, work.restart)}</View>;
}
// `seed` changes with every run, for what is mixed. The work itself is kept, see useWork.js. Joined pairs
// cannot be taken back: only a pair joined at the first try counts.
export function HandsOn({ lab, c, width, onDone, seed = 1 }) {
  const Kind = KINDS[lab.kind], work = useWork(lab.id, FIRST[lab.kind]);
  return <>{lab.kind !== 'pairs' && <WorkBar work={work} c={c} />}<Kind lab={lab} c={c} width={width} onDone={onDone} seed={seed} work={work} /></>;
}
