// The hands-on labs: a table to clean, a line to move, a learning rate to set (see core/handsOn.js).
// Nothing is picked from answers here. The learner does something, sees what comes of it, and is scored
// by the result. Each calls `onDone(score, notes, said)` when the learner says that it is finished.
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { GOAL, HEIGHTS, RATES, START, TILTS, cleaned, descend, fitError, fixScore, heightOf, lineRight, tiltOf, tuneScore, verdictOf } from './core/handsOn';
import { Button, Slider } from './ui';

// ---- A table to clean. Tap a value, then say what to do with it.
function FixLab({ lab, c, onDone }) {
  const [acts, setActs] = useState({}), [picked, setPicked] = useState(null); // picked: { row, col }
  const rows = cleaned(lab, acts), widths = lab.columns.map((name, k) => Math.max(name.length, ...lab.cards.map((card) => card.cells[k].length), 4));
  const act = (what) => { setActs((all) => { const next = { ...all }; if (what === null) delete next[picked.row]; else next[picked.row] = what === 'remove' ? { act: 'remove' } : { act: 'fix', col: picked.col }; return next; }); setPicked(null); };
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
                <Pressable key={k} onPress={() => setPicked(on ? null : { row: r, col: k })} accessibilityRole="button" accessibilityState={{ selected: on }} accessibilityLabel={`Row ${r + 1}, ${lab.columns[k]}: ${cell === '' ? 'empty' : cell}${row.gone ? ', row removed' : marked ? ', corrected' : ''}`}
                  style={{ flex: widths[k], minHeight: 36, justifyContent: 'center', paddingRight: 4, borderRadius: 6, borderWidth: on ? 2 : 0, borderColor: c.accent, backgroundColor: marked ? c.pop : 'transparent' }}>
                  <Text style={{ color: marked ? c.onPop : c.ink, fontSize: 13, lineHeight: 17, fontWeight: marked ? '800' : '500', textDecorationLine: row.gone ? 'line-through' : 'none' }}>{cell === '' ? '(empty)' : cell}</Text>
                </Pressable>
              );
            })}
          </View>
        ))}
      </View>
      {picked ? (
        <View style={{ borderRadius: 14, backgroundColor: c.panel, padding: 12, marginTop: 10, gap: 8 }}>
          <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '800' }}>Row {picked.row + 1}, {lab.columns[picked.col]}: {lab.cards[picked.row].cells[picked.col] === '' ? '(empty)' : lab.cards[picked.row].cells[picked.col]}</Text>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
            <Button c={c} title="Correct this value" onPress={() => act('fix')} />
            <Button c={c} title="Remove the row" onPress={() => act('remove')} />
            {!!acts[picked.row] && <Button c={c} title="Undo" onPress={() => act(null)} />}
          </View>
        </View>
      ) : <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 10 }}>Tap a value that looks wrong. A row that is fine needs nothing. {done === 0 ? 'Nothing changed yet.' : `${done} ${done === 1 ? 'row' : 'rows'} changed.`}</Text>}
      <View style={{ marginTop: 12 }}><Button c={c} main title="The table is clean: train on it" onPress={finish} /></View>
    </View>
  );
}

// ---- A line to move between two groups of dots.
function LineLab({ lab, c, width, onDone }) {
  const [tilt, setTilt] = useState(START.tilt), [height, setHeight] = useState(START.height), [tried, setTried] = useState(false); // the steps of the two sliders
  const side = Math.min(width - 32, 320), angle = tiltOf(tilt), level = heightOf(height), right = lineRight(lab.train, angle, level);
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
      <Slider c={c} label="Tilt of the line" text={`${angle} degrees`} count={TILTS} value={tilt} onChange={setTilt} />
      <Slider c={c} label="Height of the line" text={`${Math.round(level * 100)} percent`} count={HEIGHTS} value={height} onChange={setHeight} />
      <View style={{ marginTop: 8 }}><Button c={c} main title="Try it on new dots" onPress={finish} /></View>
    </View>
  );
}

// ---- A learning rate to set.
function TuneLab({ c, onDone }) {
  const [step, setStep] = useState(1), rate = RATES[step], losses = descend(rate), what = verdictOf(losses), last = losses[losses.length - 1];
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

export function HandsOn({ lab, c, width, onDone }) {
  return lab.kind === 'fix' ? <FixLab lab={lab} c={c} onDone={onDone} /> : lab.kind === 'line' ? <LineLab lab={lab} c={c} width={width} onDone={onDone} /> : <TuneLab c={c} onDone={onDone} />;
}
