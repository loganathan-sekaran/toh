// The backup in Google Drive, joined to the app: signing in, saving, restoring, and saving by itself
// after something was learned. core/drive.js talks to Drive, google.js signs in, store.js holds the backup.
import { useEffect, useRef } from 'react';
import { AppState } from 'react-native';
import { find, newerThere, read, save } from './core/drive';
import { dayName } from './core/journey';
import { signIn, signOut, signedIn, token } from './google';
import { backupText, peek, restoreFrom, setStored, useStored } from './store';

const ask = (...given) => fetch(...given);
let quiet = 0; // until then, changes are what a restore brought, and need no saving
const note = (change) => setStored('sync', { ...peek('sync'), ...change });

// Saves everything to the Drive. A backup that another device wrote since this one last looked is not
// written over: then `newer` holds its time, and the learner decides (see Settings). `force` writes anyway.
export async function saveToDrive({ force = false } = {}) {
  const pass = await token(), there = await find(ask, pass);
  if (!force && newerThere(there, peek('sync').at)) { note({ newer: there.at }); return { newer: there.at }; }
  const saved = await save(ask, pass, backupText(dayName(new Date())));
  note({ at: saved.at, newer: null, pending: false, error: null });
  return { at: saved.at };
}
// Puts the backup from the Drive in the place of what is on this device. Returns what `restoreFrom`
// returns, or { none: true } when the Drive holds no backup.
export async function restoreFromDrive() {
  const pass = await token(), there = await find(ask, pass);
  if (!there) return { none: true };
  quiet = Date.now() + 3000;
  const back = restoreFrom(await read(ask, pass, there.id));
  if (!back.error) note({ at: there.at, newer: null, pending: false, error: null });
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
  setStored('sync', { email: null, name: null, auto: peek('sync').auto, at: null, newer: null, pending: false, error: null });
}

const WAIT = 20000, SOON = 1500; // from a change to the save: a while for small things, at once for a finished quiz
// Saves by itself: at once when a quiz is finished, a while after anything else changed, when the app is
// put aside, and when it is opened again with something still unsaved. Draws nothing.
// What is not saved yet is remembered (`pending`), also over a closed app, and the last failure is kept
// in words (`error`) until a save goes through, for Settings to show.
export function DriveSync() {
  const [sync] = useStored('sync'), [progress] = useStored('progress'), [journey] = useStored('journey'), [quizzes] = useStored('quizzes'), [challenges] = useStored('challenges'), [learner] = useStored('learner'), [settings] = useStored('settings'), [lab] = useStored('lab');
  const on = !!sync.email && sync.auto !== false, first = useRef(true), scores = useRef(true), timer = useRef(null), busy = useRef(false);
  const run = async () => {
    clearTimeout(timer.current); timer.current = null;
    if (busy.current || !peek('sync').pending || !peek('sync').email || peek('sync').auto === false) return;
    busy.current = true;
    try { const saved = await saveToDrive(); note(saved.newer ? { error: null } : { pending: false, error: null }); }
    catch (e) { note({ error: (e && e.message) || 'The save to Google Drive failed.' }); } // it is tried again with the next change, and when the app is opened
    busy.current = false;
  };
  const soon = (wait) => { if (!timer.current || wait < WAIT) { clearTimeout(timer.current); timer.current = setTimeout(run, wait); } };
  // when the app opens with an account from before: still signed in? is there something newer? anything unsaved?
  useEffect(() => {
    if (!sync.email) return;
    signedIn().then(async (who) => {
      if (!who) { note({ email: null, name: null, at: null, newer: null, pending: false, error: null }); return; }
      const there = await find(ask, await token());
      if (newerThere(there, peek('sync').at)) note({ newer: there.at });
      else if (peek('sync').pending) run();
    }).catch(() => {});
  }, []);
  // anything that changed is to be saved, after a while
  useEffect(() => {
    if (first.current) { first.current = false; return; }
    if (!on || Date.now() < quiet) return;
    if (!peek('sync').pending) note({ pending: true });
    soon(WAIT);
  }, [progress, journey, quizzes, challenges, learner, settings, lab, on]);
  // a finished quiz or deep dive quiz is saved at once: that is when a lesson is completed
  useEffect(() => {
    if (scores.current) { scores.current = false; return; }
    if (!on || Date.now() < quiet) return;
    if (!peek('sync').pending) note({ pending: true });
    soon(SOON);
  }, [progress, challenges]);
  useEffect(() => { quiet = 0; return () => clearTimeout(timer.current); }, []);
  useEffect(() => {
    if (!on) return undefined;
    const watch = AppState.addEventListener('change', (state) => { if (state !== 'active' || peek('sync').pending) run(); });
    return () => watch.remove();
  }, [on]);
  return null;
}
