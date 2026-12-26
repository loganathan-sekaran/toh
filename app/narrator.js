// The voice of Professor Pico: the device's own text-to-speech, with the voice and speed chosen in Settings.
import { Platform } from 'react-native';
import * as Speech from 'expo-speech';
import { speedOf } from './classes';
import { peek } from './store';
import { RATES, listVoices } from './core/voices';

export const canSpeak = Platform.OS !== 'web' || (typeof window !== 'undefined' && 'speechSynthesis' in window);

let known = null;
// The English voices on this device. Some browsers never answer when they have none, so
// the wait is limited, and an empty answer is asked for again next time.
export async function findVoices() {
  if (known) return known;
  if (!canSpeak) return [];
  let found = [];
  try {
    found = await Promise.race([Speech.getAvailableVoicesAsync(), new Promise((done) => setTimeout(() => done([]), 3000))]);
  } catch (e) { /* none */ }
  const list = listVoices(found || []);
  if (list.length > 0) known = list;
  return list;
}
if (canSpeak) findVoices();

let speaking = 0; // since when, or 0. It takes him a moment to begin
export const isSpeaking = () => speaking > 0 && Date.now() - speaking > 300 && Date.now() - speaking < 60000;

// `text` is one text, or a list of pieces to say one after the other. The events are told which piece it is.
export function say(text, { voice, rate: chose }, events = {}) {
  const rate = speedOf(chose, peek('learner').grade);
  if (!canSpeak) return;
  // A voice that is no longer on the device is left out, and the device's own choice is used.
  // (Phones do that themselves. A browser would pick its first voice, in any language.)
  const here = known ? known.some((v) => v.id === voice) : Platform.OS !== 'web';
  const chosen = voice && here ? { voice } : {}, pieces = [].concat(text), tell = (what, k, e) => { if (events[what]) events[what](k, e); };
  try {
    speaking = Date.now();
    pieces.forEach((piece, k) => {
      const end = (what) => (e) => { if (k === pieces.length - 1) speaking = 0; tell(what, k, e); };
      Speech.speak(piece, {
        rate: RATES[rate] || RATES.normal, ...chosen, onDone: end('onDone'), onError: end('onError'),
        onStart: (e) => { if (k > 0) speaking = Date.now() - 301; tell('onStart', k, e); }, // the pause between two pieces is no silence
        onBoundary: events.onBoundary ? (e) => tell('onBoundary', k, e) : undefined,
      });
    });
  } catch (e) { /* no voice here */ }
}

export function hush() {
  speaking = 0;
  if (canSpeak) { try { Speech.stop(); } catch (e) { /* no voice here */ } }
}
