// Draws many scenes of the stage on one page, to look them over after a change. Not part of the app.
//   1. for a moment, let index.js hold only: import './scripts/SceneSheet';
//   2. npx expo export --platform web --output-dir /tmp/sheet, and serve that folder
//   3. open it with ?from=0&n=42 for the first 42 scenes. &at=0.5 shows them half way through the
//      sentence, and &dark=1 on the dark side of the theme. The window should be 1590 wide.
//      ?only=3,17,40 shows just those scenes, by their number.
//   4. put index.js back
import { useEffect, useRef } from 'react';
import { View, Text } from 'react-native';
import { registerRootComponent } from 'expo';
import { Stage } from '../Stage';
import { SCENES } from '../scenes';
import { find, sides } from '../core/themes';
const q = new URLSearchParams(window.location.search), part = Number(q.get('at') || 1), first = Number(q.get('from') || 0), n = Number(q.get('n') || 12), dark = q.get('dark'), only = q.get('only');
const c = sides(find('pico', []) || find())[dark ? 'dark' : 'light'];
const FREE = { left: 0, right: 0, top: 0, foot: 0 };
function One({ s }) {
  const listen = useRef(null);
  useEffect(() => { const t = setTimeout(() => listen.current(Math.round(part * s.length)), 400); return () => clearTimeout(t); }, []);
  return <View style={{ width: 256, height: 176, margin: 4 }}><View style={{ height: 154, borderRadius: 12, overflow: 'hidden' }}><Stage words={s} scenes={[SCENES[s]]} c={c} listen={listen} label="x" free={FREE} /></View><Text style={{ fontSize: 10, color: c.ink }}>{s}</Text></View>;
}
const Sheet = () => <View style={{ flexDirection: 'row', flexWrap: 'wrap', width: 1590, flexShrink: 0, alignContent: 'flex-start', backgroundColor: c.page }}>{(only ? only.split(',').map((i) => Object.keys(SCENES)[i]) : Object.keys(SCENES).slice(first, first + n)).map((s) => <One key={s} s={s} />)}</View>;
registerRootComponent(Sheet);
