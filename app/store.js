// What the app remembers between visits: your settings, what you have finished, and what
// you have made. Each is a named value kept on the device. If the device refuses to store
// anything, the values still work until the app is closed.
import { useCallback, useSyncExternalStore } from 'react';
import { EMPTY } from './core/journey';
import AsyncStorage from '@react-native-async-storage/async-storage';

const PREFIX = 'ai-tutor:';
const DEFAULTS = {
  themes: { own: [] }, // the learner's own themes: see core/themes.js
  settings: { theme: 'auto', look: 'pico', voice: null, rate: 'normal', sound: true, effects: 'soft', calm: false, awake: true, goal: 50, remind: false, remindAt: 18 * 60 }, // `theme` is light, dark or auto, `look` the theme's key, `sound` is Pico's voice and `effects` the sound effects, `awake` keeps the screen on, remindAt in minutes after midnight
  lab: { projects: [] }, // the use cases a learner has made
  learner: { name: '', title: '', asked: false, voiced: false, grade: null, level: null, rating: null, part: 0, test: null }, // the name and title, whether they and the voice were asked for, the set of texts (a class, or 'none' or 'depth'), the level they chose, and where the starting test put them: see classes/index.js
  met: { times: 0 }, // how often Professor Pico has said hello
  journey: { ...EMPTY }, // days, badges, bookmarks: see core/journey.js
  progress: {}, // the best quiz score of each lesson: { lesson: { right, of } }
};
const values = { ...DEFAULTS }, listeners = new Set();

// Read everything once, before the first screen is drawn.
export async function loadStore() {
  for (const name of Object.keys(DEFAULTS)) {
    try {
      const saved = JSON.parse(await AsyncStorage.getItem(PREFIX + name));
      if (saved && typeof saved === 'object') values[name] = Array.isArray(DEFAULTS[name]) ? saved : { ...DEFAULTS[name], ...saved };
    } catch (e) { /* nothing saved, or storage is not allowed here */ }
  }
  listeners.forEach((tell) => tell());
}

function write(name, value) {
  values[name] = value;
  listeners.forEach((tell) => tell());
  try { AsyncStorage.setItem(PREFIX + name, JSON.stringify(value)).catch(() => {}); } catch (e) { /* kept until the app closes */ }
}

const subscribe = (tell) => { listeners.add(tell); return () => listeners.delete(tell); };

// The value now, outside a component.
export const peek = (name) => values[name];

// A value and a way to change it. `change` takes the fields to replace, or a function from
// the old value to the new one.
export function useStored(name) {
  const value = useSyncExternalStore(subscribe, () => values[name], () => values[name]);
  const change = useCallback((next) => write(name, typeof next === 'function' ? next(values[name]) : { ...values[name], ...next }), [name]);
  return [value, change];
}
