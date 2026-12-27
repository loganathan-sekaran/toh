// The Themes screen: ten base themes, and the learner's own, which start as a copy of any theme.
// Every change shows at once in the whole app and is saved as it is made.
import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { Pager } from './Pager';
import { BackHandler, Platform, Pressable, ScrollView, Text, View } from 'react-native';
import { BASE, SEEDS, changed, copyOf, find, freeName, fromHsl, isHex, sides, toHsl } from './core/themes';
import { useStored } from './store';
import { Button, Field, Heading, Segments, Slider, styles } from './ui';

export function Swatches({ theme, size = 40 }) {
  const { light, dark } = sides(theme);
  return (
    <View accessible={false} style={{ width: size, height: size, borderRadius: size / 2, overflow: 'hidden', flexDirection: 'row', borderWidth: 1.5, borderColor: light.line }}>
      {[light, dark].map((p, i) => <View key={i} style={{ flex: 1, backgroundColor: p.page }}><View style={{ height: '34%', backgroundColor: p.hero }} /><View style={{ height: '33%', backgroundColor: p.accent }} /></View>)}
    </View>
  );
}

// A small picture of the app in one side of a theme.
function Mini({ p, tall = 74 }) {
  return (
    <View style={{ flex: 1, height: tall, backgroundColor: p.page, padding: 6, gap: 5 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 4 }}><View style={{ width: 12, height: 12, borderRadius: 6, backgroundColor: p.pop }} /><Text style={{ color: p.ink, fontSize: 12, lineHeight: 14, fontWeight: '800' }}>Aa</Text></View>
      <View style={{ flex: 1, borderRadius: 5, backgroundColor: p.panel, padding: 4, justifyContent: 'space-between' }}><View style={{ height: 4, width: '80%', borderRadius: 2, backgroundColor: p.soft }} /><View style={{ height: 8, borderRadius: 4, backgroundColor: p.accent }} /></View>
      <View style={{ height: 6, borderRadius: 3, backgroundColor: p.hero }} />
    </View>
  );
}

function Tile({ theme, on, onPress, onEdit, wide, c }) {
  const { light, dark } = sides(theme);
  return (
    <View style={{ width: wide }}>
      <Pressable onPress={onPress} role="radio" aria-checked={on} aria-label={theme.name} style={{ borderRadius: 14, borderWidth: 3, borderColor: on ? c.accent : c.line, overflow: 'hidden', backgroundColor: c.panel }}>
        <View style={{ flexDirection: 'row' }}><Mini p={light} /><Mini p={dark} /></View>
        <View style={{ minHeight: 40, justifyContent: 'center', paddingHorizontal: 9, paddingVertical: 5 }}><Text style={{ color: c.ink, fontSize: 15, lineHeight: 19, fontWeight: '800' }}>{on ? '✓ ' : ''}{theme.name}</Text></View>
      </Pressable>
      {onEdit && <Pressable onPress={onEdit} accessibilityRole="button" accessibilityLabel={`Edit ${theme.name}`} style={{ minHeight: 44, justifyContent: 'center', alignItems: 'center' }}><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>Edit</Text></Pressable>}
    </View>
  );
}

// ---- Picking one colour.
const HUES = [0, 20, 40, 55, 90, 140, 170, 200, 225, 255, 285, 325], SHADES = [[0.75, 0.88], [0.8, 0.68], [0.75, 0.48], [0.75, 0.32], [0.6, 0.16]], GREYS = ['#ffffff', '#f2f2f2', '#d0d0d0', '#9a9a9a', '#666666', '#3a3a3a', '#161616', '#000000'];
// The field of colours is drawn again only when another of them is chosen, so the sliders stay quick.
const ALL = [...SHADES.map(([s, l]) => HUES.map((h) => fromHsl({ h, s, l }))), GREYS];
const Grid = memo(function Grid({ chosen, onPick, edge }) {
  return (
    <View style={{ borderRadius: 8, overflow: 'hidden' }}>
      {ALL.map((line, i) => <View key={i} style={{ flexDirection: 'row' }}>{line.map((colour) => <Pressable key={colour} onPress={() => onPick(colour)} accessibilityRole="button" accessibilityLabel={`Colour ${colour}`} style={{ flex: 1, height: 32, backgroundColor: colour, borderWidth: colour === chosen ? 3 : 0, borderColor: edge }} />)}</View>)}
    </View>
  );
});
function Picker({ value, onChange, c }) {
  const [hsl, setHsl] = useState(() => toHsl(value)), [typed, setTyped] = useState(value), mine = useRef(value);
  // changed from outside, by "Undo all"
  useEffect(() => { if (value !== mine.current) { mine.current = value; setHsl(toHsl(value)); setTyped(value); } }, [value]);
  const give = (colour, next) => { mine.current = colour; setTyped(colour); setHsl(next || toHsl(colour)); onChange(colour); };
  const move = (part) => { const next = { ...hsl, ...part }; give(fromHsl(next), next); };
  const latest = useRef(give); latest.current = give;
  const pick = useCallback((colour) => latest.current(colour), []);
  return (
    <View style={{ borderRadius: 14, backgroundColor: c.panel, padding: 12, marginTop: 6 }}>
      <Grid chosen={ALL.some((line) => line.includes(value)) ? value : null} onPick={pick} edge={c.ink} />
      {[['Colour', 'h', 72, 5], ['Strength', 's', 21, 0.05], ['Brightness', 'l', 41, 0.025]].map(([name, key, count, one]) => (
        <View key={key} style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          <Text style={{ width: 80, color: c.ink, fontSize: 14, fontWeight: '700' }}>{name}</Text>
          <View style={{ flex: 1 }}><Slider c={c} label={name} text={key === 'h' ? `${Math.round(hsl.h)} degrees` : `${Math.round(hsl[key] * 100)} percent`} count={count} value={Math.min(count - 1, Math.round(hsl[key] / one))} onChange={(k) => move({ [key]: k * one })} /></View>
        </View>
      ))}
      <Field c={c} label="Colour code" value={typed} max={7} onChange={(t) => { setTyped(t); const code = t.startsWith('#') ? t : `#${t}`; if (isHex(code)) give(code.toLowerCase()); }} placeholder="#0e5a5e" />
    </View>
  );
}

function Preview({ p }) {
  return (
    <View accessible accessibilityRole="image" accessibilityLabel="A preview of the theme" style={{ borderRadius: 16, overflow: 'hidden', borderWidth: 2, borderColor: p.line, marginTop: 12 }}>
      <View style={{ backgroundColor: p.hero, padding: 10 }}><Text style={{ color: '#ffffff', fontSize: 15, fontWeight: '800' }}>Start screen</Text></View>
      <View style={{ backgroundColor: p.page, padding: 12, gap: 8 }}>
        <Text style={{ color: p.ink, fontSize: 17, fontWeight: '800' }}>A lesson</Text>
        <Text style={{ color: p.soft, fontSize: 14, lineHeight: 19 }}>Softer text, and <Text style={{ color: p.accent, fontWeight: '700' }}>a link ›</Text></Text>
        <View style={{ flexDirection: 'row', gap: 8, alignItems: 'center', backgroundColor: p.panel, borderRadius: 12, padding: 10 }}>
          <View style={{ width: 40, height: 40, borderRadius: 8, backgroundColor: p.board }} />
          <View style={{ flex: 1 }}><Text style={{ color: p.ink, fontSize: 15, fontWeight: '700' }}>A card</Text><View style={{ height: 8, borderRadius: 4, backgroundColor: p.line, marginTop: 5 }}><View style={{ height: 8, width: '60%', borderRadius: 4, backgroundColor: p.bar }} /></View></View>
        </View>
        <View style={{ flexDirection: 'row', gap: 8 }}>
          <View style={{ flex: 1, borderRadius: 10, padding: 9, alignItems: 'center', backgroundColor: p.accent }}><Text style={{ color: p.onAccent, fontSize: 15, fontWeight: '700' }}>Button</Text></View>
          <View style={{ flex: 1, borderRadius: 10, padding: 9, alignItems: 'center', backgroundColor: p.pop }}><Text style={{ color: p.onPop, fontSize: 15, fontWeight: '700' }}>Highlight</Text></View>
        </View>
      </View>
    </View>
  );
}

const Top = ({ c, title, back, onBack }) => (
  <View style={{ flexDirection: 'row', alignItems: 'center', height: 48, paddingHorizontal: 8 }}>
    <Pressable onPress={onBack} accessibilityRole="button" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ {back}</Text></Pressable>
    <Text accessibilityRole="header" numberOfLines={1} style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 8 }}>{title}</Text>
  </View>
);

// The parts of the theme editor, side by side (see Pager.js).
const EDITS = [['theme', 'Theme', 'Name and preview'], ['colours', 'Colours', 'Colours of the theme'], ['more', 'More', 'Copy, undo, delete']];

function Editor({ theme, c, dark, bottom, onBack, set, copy, remove }) {
  const [side, setSide] = useState(dark ? 'dark' : 'light'), [open, setOpen] = useState('accent'), [name, setName] = useState(theme.name), [sure, setSure] = useState(false), [part, setPart] = useState('theme');
  const before = useRef(theme).current, p = sides(theme)[side], other = side === 'light' ? 'dark' : 'light', touched = SEEDS.some((s) => before.light[s.key] !== theme.light[s.key] || before.dark[s.key] !== theme.dark[s.key]);
  return (
    <>
      <Top c={c} title={theme.name} back="Themes" onBack={onBack} />
      <Pager pages={EDITS} page={part} onPage={setPart} c={c} bottom={bottom} words={['The page before', 'The next page']}>
        {part === 'theme' && <View style={{ paddingHorizontal: 16 }}>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Made from {theme.from}. Changes are saved as you make them.</Text>
          <Field c={c} label="Name of the theme" value={name} max={30} placeholder="A name" onChange={(t) => { setName(t); if (t.trim()) set({ name: t.trim() }); }} />
        </View>}
        {part !== 'more' && <Segments options={{ light: 'Light side', dark: 'Dark side' }} value={side} onChange={setSide} c={c} />}
        {part === 'theme' && <View style={{ paddingHorizontal: 16 }}><Preview p={p} /></View>}
        {part === 'colours' && <View style={{ paddingHorizontal: 16 }}>
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20 }}>If a colour would be hard to read, a slightly darker or lighter shade is used.</Text>
          {SEEDS.map((s) => {
            const on = open === s.key, colour = theme[side][s.key];
            return (
              <View key={s.key} style={{ marginTop: 6 }}>
                <Pressable onPress={() => setOpen(on ? null : s.key)} accessibilityRole="button" aria-expanded={on} style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 50, borderRadius: 12, borderWidth: 2, borderColor: on ? c.accent : c.line, paddingHorizontal: 10 }}>
                  <View style={{ width: 32, height: 32, borderRadius: 16, backgroundColor: colour, borderWidth: 1.5, borderColor: c.soft }} />
                  <Text style={{ flex: 1, color: c.ink, fontSize: 16, fontWeight: '700' }}>{s.name}</Text><Text style={{ color: c.soft, fontSize: 14 }}>{colour}</Text>
                </Pressable>
                {on && <Picker key={side} value={colour} c={c} onChange={(v) => set({ [side]: { [s.key]: v } })} />}
              </View>
            );
          })}
        </View>}
        {part === 'more' && <View style={{ paddingHorizontal: 16 }}>
          <View style={{ gap: 8, marginTop: 16 }}>
            <Button c={c} title={`Use the button, start and highlight colours for the ${other} side too`} onPress={() => set({ [other]: { accent: theme[side].accent, hero: theme[side].hero, pop: theme[side].pop } })} />
            <Button c={c} title="Undo all changes" disabled={!touched} onPress={() => set({ light: before.light, dark: before.dark })} />
            <Button c={c} title="Make a copy" onPress={copy} />
            <Button c={c} title={sure ? 'Yes, delete it for good' : 'Delete this theme'} onPress={() => { if (sure) remove(); else setSure(true); }} />
            <Button c={c} main title="Done" onPress={onBack} />
          </View>
        </View>}
      </Pager>
    </>
  );
}

export function Themes({ c, dark, width, bottom, onBack }) {
  const [settings, change] = useStored('settings'), [{ own }, store] = useStored('themes'), [editing, setEditing] = useState(null);
  const now = find(settings.look, own), edited = own.find((t) => t.key === editing), wide = Math.floor((width - 32 - 10) / 2);
  const use = (key) => change({ look: key });
  // The new theme is put into use and opened, so that every change shows at once.
  const copy = (from) => { const t = copyOf(from, own, Date.now()); store(({ own: list }) => ({ own: [...list, { ...t, name: freeName(t.name, list) }] })); use(t.key); setEditing(t.key); };
  const set = (part) => store(({ own: list }) => ({ own: changed(list, editing, part) }));
  const remove = () => { const gone = edited; store(({ own: list }) => ({ own: list.filter((t) => t.key !== gone.key) })); if (settings.look === gone.key) use(([...BASE, ...own].find((t) => t.name === gone.from && t.key !== gone.key) || BASE[0]).key); setEditing(null); };
  // The Android back button closes the editor first.
  useEffect(() => {
    if (Platform.OS !== 'android' || !editing) return undefined;
    const press = BackHandler.addEventListener('hardwareBackPress', () => { setEditing(null); return true; });
    return () => press.remove();
  }, [editing]);
  return (
    <View style={{ flex: 1, width, alignSelf: 'center' }}>
      {edited ? <Editor key={edited.key} theme={edited} c={c} dark={dark} bottom={bottom} onBack={() => setEditing(null)} set={set} copy={() => copy(edited)} remove={remove} /> : (
        <>
          <Top c={c} title="Themes" back="Settings" onBack={onBack} />
          <ScrollView contentContainerStyle={{ paddingBottom: bottom + 24 }}>
            <Segments options={{ auto: 'System', light: 'Light', dark: 'Dark' }} value={settings.theme} onChange={(theme) => change({ theme })} c={c} />
            <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, paddingHorizontal: 16, marginTop: 8 }}>{settings.theme === 'auto' ? 'The app turns dark when your device does.' : `The app stays ${settings.theme}, whatever your device does.`} Each theme has both sides.</Text>
            <View style={styles.block}><Heading c={c}>Your own themes</Heading></View>
            {own.length === 0 && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, paddingHorizontal: 16 }}>None yet. Choose a theme you like and make your own from it.</Text>}
            {own.length > 0 && <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 10, paddingHorizontal: 16, marginTop: 8 }}>{own.map((t) => <Tile key={t.key} theme={t} on={now.key === t.key} onPress={() => use(t.key)} onEdit={() => { use(t.key); setEditing(t.key); }} wide={wide} c={c} />)}</View>}
            <View style={{ paddingHorizontal: 16, marginTop: 10 }}><Button c={c} main title={`Make my own from ${now.name}`} onPress={() => copy(now)} /></View>
            <View style={styles.block}><Heading c={c}>Base themes</Heading></View>
            <View accessibilityRole="radiogroup" style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 10, paddingHorizontal: 16, marginTop: 8 }}>{BASE.map((t) => <Tile key={t.key} theme={t} on={now.key === t.key} onPress={() => use(t.key)} wide={wide} c={c} />)}</View>
          </ScrollView>
        </>
      )}
    </View>
  );
}
