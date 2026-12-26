// Holds the phone's screen the way the learner chose: on its side, upright, or as the phone is held.
// A web page cannot do that. There the app follows the shape of the window.
import { useEffect } from 'react';
import { Platform } from 'react-native';
import * as ScreenOrientation from 'expo-screen-orientation';

export const canTurn = Platform.OS !== 'web';
const { LANDSCAPE, PORTRAIT_UP } = ScreenOrientation.OrientationLock;

export function useTurn(screen) {
  useEffect(() => {
    if (!canTurn) return;
    // either way round on its side, whichever hand it lies in
    const turn = screen === 'auto' ? ScreenOrientation.unlockAsync() : ScreenOrientation.lockAsync(screen === 'wide' ? LANDSCAPE : PORTRAIT_UP);
    turn.catch(() => {}); // a device that does not turn stays as it is
  }, [screen]);
}
