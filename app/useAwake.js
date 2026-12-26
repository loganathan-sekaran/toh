// Keeps the screen from switching off while the app is open and in front, if Settings says so.
// The phone goes back to its own habit as soon as the app is left or closed.
import { useEffect } from 'react';
import { AppState } from 'react-native';
import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';

const TAG = 'ai-tutor';
// One after the other, so that a quick off and on ends in the right state. Some browsers refuse,
// and then the screen just does what it always did.
let queue = Promise.resolve();
const then = (step) => { queue = queue.then(step).catch(() => {}); };

export function useAwake(wanted) {
  useEffect(() => {
    if (!wanted) return undefined;
    const hold = () => then(() => activateKeepAwakeAsync(TAG)), free = () => then(() => deactivateKeepAwake(TAG));
    if (AppState.currentState !== 'background') hold();
    // a browser lets go of the screen whenever its tab is hidden, so it is asked again on coming back
    const watch = AppState.addEventListener('change', (state) => { if (state === 'active') hold(); else if (state === 'background') free(); });
    return () => { watch.remove(); free(); };
  }, [wanted]);
}
