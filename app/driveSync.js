// The backup in Google Drive, joined to the app: signing in, saving, restoring, and saving by itself
// after something was learned. core/drive.js talks to Drive, google.js signs in, store.js holds the backup.
import { useEffect, useRef } from 'react';
import { AppState } from 'react-native';
import { find, newerThere, read, save } from './core/drive';
import { dayName } from './core/journey';
import { signIn, signOut, signedIn, token } from './google';
import { backupText, peek, restoreFrom, setStored, useStored } from './store';

const ask = (...given) => fetch(...given);
const note = (change) => setStored('sync', { ...peek('sync'), ...change });

// Saves everything to the Drive. A backup that another device wrote since this one last looked is not
// written over: then `newer` holds its time, and the learner decides (see Settings). `force` writes anyway.
export async function saveToDrive({ force = false } = {}) {
  const pass = await token(), there = await find(ask, pass);
  if (!force && newerThere(there, peek('sync').at)) { note({ newer: there.at }); return { newer: there.at }; }
  const saved = await save(ask, pass, backupText(dayName(new Date())));
  note({ at: saved.at, newer: null });
  return { at: saved.at };
}
// Puts the backup from the Drive in the place of what is on this device. Returns what `restoreFrom`
// returns, or { none: true } when the Drive holds no backup.
export async function restoreFromDrive() {
  const pass = await token(), there = await find(ask, pass);
  if (!there) return { none: true };
  const back = restoreFrom(await read(ask, pass, there.id));
  if (!back.error) note({ at: there.at, newer: null });
  return back;
}
// Signs in, and looks what the Drive holds. Returns { email, there } or null when the learner turned back.
export async function connect() {
  const who = await signIn();
  if (!who) return null;
  note({ email: who.email, name: who.name, newer: null });
  const there = await find(ask, await token());
  if (there) note({ newer: there.at }); // a backup from before, or from another device: the learner chooses
  return { email: who.email, there };
}
export async function disconnect() {
  await signOut();
  setStored('sync', { email: null, name: null, auto: peek('sync').auto, at: null, newer: null });
}

const WAIT = 20000; // from a change to the save, so that not every answer and every sentence is saved by itself
// Saves by itself: a while after something changed, and when the app is put aside. Draws nothing.
export function DriveSync() {
  const [sync] = useStored('sync'), [progress] = useStored('progress'), [journey] = useStored('journey'), [quizzes] = useStored('quizzes'), [challenges] = useStored('challenges'), [learner] = useStored('learner'), [settings] = useStored('settings'), [lab] = useStored('lab');
  const on = !!sync.email && sync.auto !== false, first = useRef(true), due = useRef(false), timer = useRef(null);
  const run = () => { if (!due.current) return; due.current = false; saveToDrive().catch(() => { due.current = true; }); }; // no connection: it is tried again with the next change
  // when the app opens with an account from before: still signed in? and is there something newer?
  useEffect(() => {
    if (!sync.email) return;
    signedIn().then(async (who) => {
      if (!who) { note({ email: null, name: null, at: null, newer: null }); return; }
      const there = await find(ask, await token());
      if (newerThere(there, peek('sync').at)) note({ newer: there.at });
    }).catch(() => {});
  }, []);
  useEffect(() => {
    if (first.current) { first.current = false; return undefined; }
    if (!on) return undefined;
    due.current = true;
    // one save a while after the first change: more changes in between do not put it off
    if (!timer.current) timer.current = setTimeout(() => { timer.current = null; run(); }, WAIT);
    return undefined;
  }, [progress, journey, quizzes, challenges, learner, settings, lab, on]);
  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => {
    if (!on) return undefined;
    const watch = AppState.addEventListener('change', (state) => { if (state !== 'active') run(); });
    return () => watch.remove();
  }, [on]);
  return null;
}
