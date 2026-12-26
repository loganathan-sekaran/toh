// The voice of Professor Pico: the device's own text-to-speech, with the voice and speed chosen in Settings.
import { Platform } from 'react-native';
import * as Speech from 'expo-speech';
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

export function say(text, { voice, rate }, events = {}) {
  if (!canSpeak) return;
  // A voice that is no longer on the device is left out, and the device's own choice is used.
  // (Phones do that themselves. A browser would pick its first voice, in any language.)
  const here = known ? known.some((v) => v.id === voice) : Platform.OS !== 'web';
  const chosen = voice && here ? { voice } : {};
  try { Speech.speak(text, { rate: RATES[rate] || RATES.normal, ...chosen, ...events }); } catch (e) { /* no voice here */ }
}

export function hush() {
  if (canSpeak) { try { Speech.stop(); } catch (e) { /* no voice here */ } }
}
