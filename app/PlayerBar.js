// The controls of a training, as on a music player: to the beginning, one step back, play or pause, one step on. Above them a line
// through the whole training, to go to any step that was made so far. What is needed only now and then stays folded up: the speed
// opens from its own small button and folds up again by itself, and the drawing can be folded away to leave its room to the panel below.
import { useEffect, useRef, useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { Slider } from './ui';

const SHOWN = 6000; // so long the speed stays open after it was last touched

function Key({ label, sign, onPress, disabled, c }) {
  return (
    <Pressable onPress={onPress} disabled={disabled} accessibilityRole="button" accessibilityLabel={label} accessibilityState={{ disabled: !!disabled }} hitSlop={2}
      style={({ pressed }) => ({ width: 46, height: 48, borderRadius: 14, alignItems: 'center', justifyContent: 'center', backgroundColor: c.panel, opacity: disabled ? 0.4 : pressed ? 0.7 : 1 })}>
      <Text style={{ color: c.ink, fontSize: 24, lineHeight: 30, fontWeight: '800' }}>{sign}</Text>
    </Pressable>
  );
}

// `line`   null, or { at, far, of, name, go }: the step it stands at, the furthest one so far, how many a training has (0 when nobody can know), and what a step is called
// `note`   what stands in its place where a training has no such line
// `speed`  { at, names, set }       `fold` { folded, set }: whether the drawing is folded away
// `next`, `back` and `skip` are { label, onPress, disabled }, and `main` is { title, onPress, disabled }
export function PlayerBar({ c, main, back, next, skip, restart, line, note, speed, fold }) {
  const [open, setOpen] = useState(false), timer = useRef(null);
  const later = () => { clearTimeout(timer.current); timer.current = setTimeout(() => setOpen(false), SHOWN); };
  useEffect(() => () => clearTimeout(timer.current), []);
  const turn = () => { if (open) clearTimeout(timer.current); else later(); setOpen(!open); };
  const chip = { height: 36, borderRadius: 18, paddingHorizontal: 12, justifyContent: 'center' };
  const of = line && Math.max(line.of || 0, line.far), words = line && `${line.name[0].toUpperCase()}${line.name.slice(1)} ${line.at}${line.of ? ` of ${of}` : ''}`;
  return (
    <View style={{ paddingHorizontal: 16, marginTop: 6 }}>
      {(line || speed) && <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, height: 46 }}>
        <View style={{ flex: 1 }}>
          {open ? <>
            <Text numberOfLines={1} style={{ color: c.ink, fontSize: 13, lineHeight: 16, height: 16, fontWeight: '700' }}>Speed: {speed.names[speed.at].toLowerCase()}</Text>
            <View style={{ marginTop: -7 }}><Slider c={c} label="Speed" text={speed.names[speed.at]} count={speed.names.length} value={speed.at} onChange={(k) => { speed.set(k); later(); }} /></View>
          </> : !line ? <Text numberOfLines={2} style={{ color: c.soft, fontSize: 14, lineHeight: 18, fontWeight: '600' }}>{note}</Text> : line.far === 0 ? <Text numberOfLines={1} style={{ color: c.soft, fontSize: 13, lineHeight: 18, fontWeight: '700' }}>{line.of ? `${of} ${line.name}s` : ''}</Text> : <>
            <Text numberOfLines={1} style={{ color: c.ink, fontSize: 13, lineHeight: 16, height: 16, fontWeight: '700' }}>{words}{line.at < line.far ? <Text style={{ color: c.accent }}>  ·  gone back</Text> : ''}</Text>
            <View style={{ marginTop: -7 }}><Slider c={c} label="Go to a step" text={words} count={of + 1} value={line.at} onChange={(k) => { const to = Math.min(k, line.far); if (to !== line.at) line.go(to); }} /></View>
          </>}
        </View>
        {speed && <Pressable onPress={turn} accessibilityRole="button" accessibilityLabel={`Speed: ${speed.names[speed.at]}. ${open ? 'Close' : 'Change it'}`} accessibilityState={{ expanded: open }} hitSlop={6}
          style={({ pressed }) => ({ ...chip, backgroundColor: open ? c.accent : c.panel, opacity: pressed ? 0.7 : 1 })}><Text numberOfLines={1} style={{ color: open ? c.onAccent : c.ink, fontSize: 13, fontWeight: '800' }}>{open ? '✓' : speed.names[speed.at]}</Text></Pressable>}
        {fold && <Pressable onPress={() => fold.set(!fold.folded)} accessibilityRole="button" accessibilityLabel={fold.folded ? 'Show the drawing again' : 'Fold the drawing away: more room below'} hitSlop={6}
          style={({ pressed }) => ({ ...chip, backgroundColor: fold.folded ? c.accent : c.panel, opacity: pressed ? 0.7 : 1 })}><Text style={{ color: fold.folded ? c.onAccent : c.ink, fontSize: 15, fontWeight: '800', transform: [{ rotate: fold.folded ? '90deg' : '-90deg' }] }}>›</Text></Pressable>}
      </View>}
      <View style={{ flexDirection: 'row', gap: 6, marginTop: 2 }}>
        {restart && <Key c={c} sign="↺" label="Start again from the beginning" disabled={restart.disabled} onPress={restart.onPress} />}
        {back && <Key c={c} sign="‹" label={back.label} disabled={back.disabled} onPress={back.onPress} />}
        <Pressable onPress={main.onPress} disabled={main.disabled} accessibilityRole="button" style={({ pressed }) => ({ flex: 1, height: 48, borderRadius: 14, paddingHorizontal: 6, alignItems: 'center', justifyContent: 'center', backgroundColor: c.accent, opacity: main.disabled ? 0.45 : pressed ? 0.75 : 1 })}>
          <Text numberOfLines={1} adjustsFontSizeToFit style={{ color: c.onAccent, fontSize: 16, fontWeight: '800' }}>{main.title}</Text>
        </Pressable>
        <Key c={c} sign="›" label={next.label} disabled={next.disabled} onPress={next.onPress} />
        {skip && <Key c={c} sign="»" label={skip.label} disabled={skip.disabled} onPress={skip.onPress} />}
      </View>
    </View>
  );
}

// Words that are needed once: open at first, and then folded up under their name.
export function Folded({ title, open: first, c, children }) {
  const [open, setOpen] = useState(first), was = useRef(first);
  if (was.current !== first) { was.current = first; setOpen(first); } // it folds up by itself when the training begins
  return (
    <View>
      <Pressable onPress={() => setOpen(!open)} accessibilityRole="button" accessibilityState={{ expanded: open }} style={{ minHeight: 44, flexDirection: 'row', alignItems: 'center', gap: 8 }}>
        <Text style={{ flex: 1, color: c.ink, fontSize: 16, fontWeight: '800' }}>{title}</Text>
        <Text style={{ color: c.accent, fontSize: 20, fontWeight: '800', transform: [{ rotate: open ? '-90deg' : '90deg' }] }}>›</Text>
      </Pressable>
      {open && children}
    </View>
  );
}
