// Sound effects and short music, made by scripts/make_sounds.py. `sound('right')` plays one. They
// follow the setting, and mix with music from another app without stopping it.
//
//   start   the opening           open, back  a screen comes or goes    pick  a choice
//   dive  into a lesson or a lab  slide  from tab to tab  turn  the next question  retry  the missed ones again
//   rise  what comes next         (see core/transitions.js for the movements that go with them)
//   next    the next idea         save        an idea is saved          right, wrong  an answer
//   pass, perfect, again  the end of a quiz   reward  a badge, a goal, a rank, a streak
//   go, done  a model starts to train, and has finished                 move, take  chess
import { Platform } from 'react-native';
import { createAudioPlayer, setAudioModeAsync } from 'expo-audio';
import { SMALL, loudness } from './core/loudness';
import { isSpeaking } from './narrator';
import { peek } from './store';

const FILES = {
  start: require('./assets/sounds/start.mp3'), open: require('./assets/sounds/open.mp3'), back: require('./assets/sounds/back.mp3'), pick: require('./assets/sounds/pick.mp3'),
  next: require('./assets/sounds/next.mp3'), save: require('./assets/sounds/save.mp3'), right: require('./assets/sounds/right.mp3'), wrong: require('./assets/sounds/wrong.mp3'),
  pass: require('./assets/sounds/pass.mp3'), perfect: require('./assets/sounds/perfect.mp3'), again: require('./assets/sounds/again.mp3'), reward: require('./assets/sounds/reward.mp3'),
  dive: require('./assets/sounds/dive.mp3'), slide: require('./assets/sounds/slide.mp3'), turn: require('./assets/sounds/turn.mp3'), retry: require('./assets/sounds/retry.mp3'), rise: require('./assets/sounds/rise.mp3'),
  go: require('./assets/sounds/go.mp3'), done: require('./assets/sounds/done.mp3'), move: require('./assets/sounds/move.mp3'), take: require('./assets/sounds/take.mp3'),
};
const players = {}; // made when first needed, and kept
let ready = false, lastAt = 0, lastName = null;

// A browser allows no sound before the first tap or key.
let allowed = Platform.OS !== 'web';
if (!allowed && typeof window !== 'undefined') {
  const allow = () => { allowed = true; window.removeEventListener('pointerdown', allow, true); window.removeEventListener('keydown', allow, true); };
  window.addEventListener('pointerdown', allow, true); window.addEventListener('keydown', allow, true);
}

export function sound(name) {
  const volume = loudness(peek('settings').effects, name, isSpeaking());
  if (!allowed || volume === 0) return;
  // when one tap would cause two, such as a tab and the screen it opens, only the first small one is heard
  const now = Date.now();
  if (now - lastAt < 120 && (SMALL.includes(name) || name === lastName)) return;
  // a reward right after the tune at the end of a quiz waits for it
  if (['reward', 'perfect'].includes(name) && ['pass', 'again', 'done'].includes(lastName) && now - lastAt < 1300) { lastAt = 0; setTimeout(() => sound(name), 1400); return; }
  lastAt = now; lastName = name;
  try {
    if (!ready) { ready = true; setAudioModeAsync({ playsInSilentMode: false, interruptionMode: 'mixWithOthers', shouldPlayInBackground: false }).catch(() => {}); }
    if (!players[name]) players[name] = createAudioPlayer(FILES[name]);
    const p = players[name];
    p.volume = volume;
    // after it has played once it stands at its end
    if (p.currentTime > 0) Promise.resolve(p.seekTo(0)).then(() => p.play()).catch(() => {}); else p.play();
  } catch (e) { /* no sound on this device */ }
}
// Whether sounds are on, for things that wait a moment for one to end.
export const soundsOn = () => allowed && loudness(peek('settings').effects, 'right', false) > 0;
