// Pieces every lesson shares: colours, theme, buttons, sliders and common styles.
import { useEffect, useMemo, useRef, useState } from 'react';
import { PanResponder, Platform, Pressable, StyleSheet, Text, TextInput, View, useColorScheme } from 'react-native';
import { useStored } from './store';

export const LIGHT = {
  page: '#ffffff', ink: '#12282c', soft: '#51666a', line: '#d5dfe0', panel: '#eef4f4',
  board: '#0e5a5e', wood: '#e9c79a', onBoard: '#ffffff', accent: '#0e5a5e', onAccent: '#ffffff',
  best: '#1f8a5b', long: '#c98a00', slips: '#d0662a', circles: '#c03a3a',
};
export const DARK = {
  page: '#0b1a1c', ink: '#eaf3f3', soft: '#9db2b5', line: '#27393c', panel: '#14282b',
  board: '#0c4a4e', wood: '#d3ae7e', onBoard: '#ffffff', accent: '#7fd6cf', onAccent: '#06201f',
  best: '#4fc48d', long: '#e8b339', slips: '#ee8a50', circles: '#ee6f6f',
};
// The choice made in Settings comes first. Left on automatic, the web page may be
// told to be light or dark by its host, and otherwise follows the device.
export function useTheme() {
  const system = useColorScheme(), [{ theme }] = useStored('settings');
  const [forced, setForced] = useState(null);
  useEffect(() => {
    if (Platform.OS !== 'web') return undefined;
    const root = document.documentElement;
    const read = () => setForced(root.dataset.theme || null);
    read();
    const watch = new MutationObserver(read);
    watch.observe(root, { attributes: true, attributeFilter: ['data-theme'] });
    return () => watch.disconnect();
  }, []);
  const dark = (theme !== 'auto' ? theme : forced || system) === 'dark';
  return { dark, c: dark ? DARK : LIGHT };
}

export function Slider({ value, count, onChange, c, label, text }) {
  const width = useRef(1), latest = useRef(onChange);
  latest.current = onChange;
  const responder = useMemo(() => {
    const set = (e) => latest.current(Math.max(0, Math.min(count - 1, Math.round((e.nativeEvent.locationX - 14) / (width.current - 28) * (count - 1)))));
    return PanResponder.create({
      onStartShouldSetPanResponder: () => true, onMoveShouldSetPanResponder: () => true,
      onPanResponderTerminationRequest: () => false, onPanResponderGrant: set, onPanResponderMove: set,
    });
  }, [count]);
  const step = (by) => onChange(Math.max(0, Math.min(count - 1, value + by)));
  const web = Platform.OS === 'web' ? {
    tabIndex: 0,
    onKeyDown: (e) => { const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (by) { e.preventDefault(); step(by); } },
  } : {};
  return (
    <View {...responder.panHandlers} {...web} accessible role="slider" aria-label={label}
      aria-valuemin={0} aria-valuemax={count - 1} aria-valuenow={value} aria-valuetext={text}
      accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
      onAccessibilityAction={(e) => step(e.nativeEvent.actionName === 'increment' ? 1 : -1)}
      onLayout={(e) => { width.current = e.nativeEvent.layout.width; }} style={styles.slider}>
      <View pointerEvents="none" style={{ marginHorizontal: 14 }}>
        <View style={{ height: 6, borderRadius: 3, backgroundColor: c.line }} />
        <View style={{ position: 'absolute', height: 6, borderRadius: 3, backgroundColor: c.accent, width: `${value / (count - 1) * 100}%` }} />
        <View style={{ position: 'absolute', left: `${value / (count - 1) * 100}%`, marginLeft: -13, top: -10, width: 26, height: 26,
          borderRadius: 13, backgroundColor: c.accent, borderWidth: 3, borderColor: c.page }} />
      </View>
    </View>
  );
}

export function Button({ title, onPress, c, main, disabled, grow }) {
  return (
    <Pressable onPress={onPress} disabled={disabled} accessibilityRole="button"
      style={({ pressed }) => [styles.button, grow && { flex: 1 }, { backgroundColor: main ? c.accent : c.panel, opacity: disabled ? 0.45 : pressed ? 0.75 : 1 }]}>
      <Text style={{ color: main ? c.onAccent : c.ink, fontSize: 16, fontWeight: '700' }}>{title}</Text>
    </Pressable>
  );
}

export const Heading = ({ children, c }) => <Text accessibilityRole="header" style={[styles.heading, { color: c.ink }]}>{children}</Text>;

// Two or three choices side by side, one of them on.
export function Segments({ options, value, onChange, c }) {
  return (
    <View accessibilityRole="tablist" style={{ flexDirection: 'row', gap: 6, marginHorizontal: 16, marginTop: 12 }}>
      {Object.entries(options).map(([key, label]) => (
        <Pressable key={key} onPress={() => onChange(key)} role="tab" aria-selected={value === key}
          style={{ flex: 1, minHeight: 44, borderRadius: 22, alignItems: 'center', justifyContent: 'center', backgroundColor: value === key ? c.accent : c.panel }}>
          <Text style={{ color: value === key ? c.onAccent : c.ink, fontSize: 15, fontWeight: '700' }}>{label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

export const percent = (share) => `${Math.floor(share * 1000) / 10}%`;

// A list of choices where one is picked, each with a name and a sentence about it.
export function Choices({ options, value, onChange, c }) {
  return (
    <View accessibilityRole="radiogroup" style={{ gap: 8, marginTop: 10, marginBottom: 26 }}>
      {Object.entries(options).map(([key, o]) => {
        const on = value === key;
        return (
          <Pressable key={key} onPress={() => onChange(key)} role="radio" aria-checked={on}
            style={{ borderRadius: 12, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: on ? c.panel : 'transparent', padding: 12 }}>
            <Text style={{ color: c.ink, fontSize: 16, fontWeight: '800' }}>{o.name}{on ? '  ✓' : ''}</Text>
            <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 2 }}>{o.about}</Text>
          </Pressable>
        );
      })}
    </View>
  );
}

export const styles = StyleSheet.create({
  header: { paddingHorizontal: 16, paddingTop: 16, paddingBottom: 14 },
  ladder: { flexDirection: 'row', gap: 6, marginTop: 12 },
  rung: { flex: 1, height: 34, borderRadius: 8, borderWidth: 2, alignItems: 'center', justifyContent: 'center' },
  block: { paddingHorizontal: 16, paddingTop: 18 },
  body: { fontSize: 16, lineHeight: 23, marginTop: 4 },
  heading: { fontSize: 20, lineHeight: 26, fontWeight: '800' },
  between: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 6 },
  buttons: { flexDirection: 'row', gap: 8, marginTop: 10 },
  button: { minHeight: 48, borderRadius: 12, paddingHorizontal: 10, alignItems: 'center', justifyContent: 'center' },
  slider: { height: 44, justifyContent: 'center', touchAction: 'pan-y', cursor: 'pointer' },
  check: { flexDirection: 'row', alignItems: 'center', minHeight: 44, gap: 10 },
  tick: { width: 24, height: 24, borderRadius: 6, borderWidth: 2, alignItems: 'center', justifyContent: 'center' },
  notes: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 12 },
  note: { borderRadius: 10, paddingHorizontal: 12, paddingVertical: 8, minWidth: 84 },
  row: { flexDirection: 'row', borderTopWidth: 1, paddingVertical: 8, marginTop: 8 },
  attempts: { flex: 1, flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  attempt: { minWidth: 40, height: 40, borderRadius: 8, paddingHorizontal: 6, alignItems: 'center', justifyContent: 'center' },
  key: { gap: 6, marginTop: 12 },
  keyItem: { flexDirection: 'row', alignItems: 'center' },
  stages: { flexDirection: 'row', gap: 6, marginTop: 8 },
  stage: { borderRadius: 14, paddingHorizontal: 12, paddingVertical: 5 },
  finished: { marginHorizontal: 16, marginTop: 18, padding: 16, borderRadius: 14 },
});

// One line of text to fill in. `onSubmit` runs when the keyboard's done key is pressed.
export function Field({ value, onChange, label, placeholder, c, onSubmit, max = 90 }) {
  return (
    <TextInput value={value} onChangeText={onChange} accessibilityLabel={label} placeholder={placeholder} placeholderTextColor={c.soft} maxLength={max}
      autoCapitalize="none" autoCorrect={false} onSubmitEditing={onSubmit} returnKeyType="done"
      style={{ minHeight: 48, borderWidth: 2, borderColor: c.line, borderRadius: 12, paddingHorizontal: 12, fontSize: 16, color: c.ink, backgroundColor: c.page, marginTop: 8 }} />
  );
}

// Named bars from 0 to 1, longest first or in the order given. `marked` stands out.
export function Chances({ rows, c, marked }) {
  return (
    <View style={{ gap: 5, marginTop: 8 }}>
      {rows.map(([name, share, colour]) => (
        <View key={name} style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          <Text numberOfLines={1} style={{ width: 76, color: c.ink, fontSize: 15, fontWeight: name === marked ? '800' : '500' }}>{name}</Text>
          <View style={{ flex: 1, height: 14, borderRadius: 7, backgroundColor: c.panel }}><View style={{ height: 14, borderRadius: 7, backgroundColor: colour || (name === marked ? c.best : c.accent), width: `${Math.max(1, Math.min(1, share) * 100)}%` }} /></View>
          <Text style={{ width: 44, textAlign: 'right', color: c.soft, fontSize: 14 }}>{Math.round(share * 100)}%</Text>
        </View>
      ))}
    </View>
  );
}
