// What the app remembers between visits: your settings, what you have finished, and what
// you have made. Each is a named value kept on the device. If the device refuses to store
// anything, the values still work until the app is closed.
import { useCallback, useSyncExternalStore } from 'react';
import { isTesting } from './core/edition';
import { EMPTY, introduced } from './core/journey';
import { ALONE, PERSONAL, added, removed, sound as checked, storageKey, switched } from './core/profiles';
import { pack, unpack } from './core/backup';
import AsyncStorage from '@react-native-async-storage/async-storage';

const DEFAULTS = {
  profiles: ALONE, // who uses the app: see core/profiles.js. The values it calls personal are kept for each of them
  themes: { own: [] }, // the learner's own themes: see core/themes.js
  settings: { theme: 'auto', look: 'pico', voice: null, rate: null, sound: true, captions: true, caption: {}, readQuiz: null, stars: 1, effects: 'soft', muted: null, greet: false, testing: isTesting(), calm: false, awake: true, screen: null, goal: 50, remind: false, remindAt: 18 * 60 }, // `testing` opens every lesson, quiz and lab whatever was done before. It counts only in the testing version of the app (see core/edition.js), where it is on at first, and Settings turns it off. // `theme` is light, dark or auto, `look` the theme's key, `rate` how fast he speaks, null until it is chosen (see speedOf in classes), `sound` is Pico's voice and `captions` the words over the scenes and `caption` how they look (see core/captions.js), `readQuiz` whether quiz questions are read aloud by themselves (null: only to the younger classes), `effects` the sound effects, `awake` keeps the screen on, `screen` is wide (landscape), tall (portrait) or auto (as the phone is held), and null before it was chosen, remindAt in minutes after midnight
  lab: { projects: [] }, // the use cases a learner has made
  learner: { name: '', title: '', asked: false, voiced: false, turned: false, grade: null, level: null, rating: null, part: 0, test: null, photo: null, toured: false, stage: null, knows: [] }, // who is learning and what they know already (see classes/stages.js), the name and title, whether they, the voice and the way of holding the phone were asked for, the set of texts (a class, or 'none' or 'depth'), the level they chose, and where the starting test put them: see classes/index.js. `photo` is { photo } or { pic }, see Avatar.js
  sync: { email: null, name: null, auto: true, at: null }, // the Google account for the backup in Drive, and when this device last wrote or read it there
  met: { times: 0 }, // how often Professor Pico has said hello
  journey: { ...EMPTY }, // days, badges, bookmarks: see core/journey.js
  progress: {}, // the best quiz score of each lesson: { lesson: { right, of } }
  reads: { done: {} }, // the lessons that were read to their end, by their own key: see core/flow.js
  tries: { kept: {} }, // what was typed or set in the lessons: see useKept.js
  drafts: { work: {} }, // the work in each lab so far (see useWork.js): apart from `labs`, because it changes with every tap and the home screen listens to that
  labs: { best: {} }, // the labs of the lessons: the best run of each, as { 'lesson:number': { right, of } } (see core/labs.js)
  challenges: { best: {}, days: {} }, // the challenge quizzes: the best score of each lesson, and the days one was taken
  quizzes: {}, // the last quiz of each lesson, to look at again: see core/review.js
};
const values = { ...DEFAULTS }, listeners = new Set();

const people = {}; // the personal values of everybody, by profile

async function read(name, id) {
  try {
    const saved = JSON.parse(await AsyncStorage.getItem(storageKey(name, id)));
    // before there was a speed for young children, everybody began with the normal one
    if (name === 'settings' && saved && saved.rate === 'normal' && saved.screen === undefined) saved.rate = null;
    if (saved && typeof saved === 'object') return { ...DEFAULTS[name], ...(name === 'journey' ? introduced(saved) : saved) };
  } catch (e) { /* nothing saved, or storage is not allowed here */ }
  return DEFAULTS[name];
}
const personal = async (id) => Object.fromEntries(await Promise.all(PERSONAL.map(async (name) => [name, await read(name, id)])));

// Read everything once, before the first screen is drawn.
export async function loadStore() {
  values.profiles = checked(await read('profiles'));
  for (const name of Object.keys(DEFAULTS)) if (name !== 'profiles' && !PERSONAL.includes(name)) values[name] = await read(name);
  for (const id of values.profiles.list) people[id] = await personal(id);
  Object.assign(values, people[values.profiles.active]);
  listeners.forEach((tell) => tell());
}

function write(name, value) {
  const id = values.profiles.active;
  values[name] = value;
  if (PERSONAL.includes(name)) people[id] = { ...people[id], [name]: value };
  listeners.forEach((tell) => tell());
  try { AsyncStorage.setItem(storageKey(name, id), JSON.stringify(value)).catch(() => {}); } catch (e) { /* kept until the app closes */ }
}

// ---- Profiles. App.js draws everything afresh when another one becomes active.
function become(next) {
  if (next === values.profiles) return;
  if (!people[next.active]) people[next.active] = Object.fromEntries(PERSONAL.map((name) => [name, DEFAULTS[name]]));
  Object.assign(values, people[next.active]);
  write('profiles', next);
}
export const switchProfile = (id) => become(switched(values.profiles, id));
export const addProfile = () => become(added(values.profiles, Date.now().toString(36)));
export function removeProfile(id) {
  const next = removed(values.profiles, id);
  if (next === values.profiles) return;
  become(next);
  delete people[id];
  try { AsyncStorage.multiRemove(PERSONAL.map((name) => storageKey(name, id))).catch(() => {}); } catch (e) { /* nothing was kept */ }
}
// ---- Backup. See core/backup.js for what the text holds.
export const backupText = (day) => pack(values.profiles, people, values.themes, day);
// Puts a backup in the place of everything the app remembers. Returns what was read (see `unpack`), with
// `error` when the text is no backup: then nothing is changed.
export function restoreFrom(text) {
  const back = unpack(text);
  if (back.error) return back;
  const old = values.profiles.list;
  try { AsyncStorage.multiRemove(old.flatMap((id) => PERSONAL.map((name) => storageKey(name, id)))).catch(() => {}); } catch (e) { /* nothing was kept */ }
  for (const id of Object.keys(people)) delete people[id];
  for (const id of back.profiles.list) {
    people[id] = Object.fromEntries(PERSONAL.map((name) => [name, { ...DEFAULTS[name], ...(name === 'journey' ? introduced(back.people[id][name]) : back.people[id][name]) }]));
    for (const name of PERSONAL) { try { AsyncStorage.setItem(storageKey(name, id), JSON.stringify(people[id][name])).catch(() => {}); } catch (e) { /* kept until the app closes */ } }
  }
  values.themes = back.themes;
  try { AsyncStorage.setItem(storageKey('themes'), JSON.stringify(back.themes)).catch(() => {}); } catch (e) { /* kept until the app closes */ }
  Object.assign(values, people[back.profiles.active]);
  write('profiles', back.profiles);
  return back;
}
// Everybody's values, in order: [{ id, learner, journey, settings, ... }].
export const everybody = () => values.profiles.list.map((id) => ({ id, ...people[id] }));

const subscribe = (tell) => { listeners.add(tell); return () => listeners.delete(tell); };

// The value now, outside a component, and a way to replace it from there.
export const peek = (name) => values[name];
export const setStored = (name, value) => write(name, value);

// A value and a way to change it. `change` takes the fields to replace, or a function from
// the old value to the new one.
export function useStored(name) {
  const value = useSyncExternalStore(subscribe, () => values[name], () => values[name]);
  const change = useCallback((next) => write(name, typeof next === 'function' ? next(values[name]) : { ...values[name], ...next }), [name]);
  return [value, change];
}
