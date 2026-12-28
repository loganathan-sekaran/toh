// Whether the learner is in the middle of something that should not be interrupted: a quiz that is
// under way, or a lesson that is being read. A celebration waits until that is over (see Celebrate.js).
import { useEffect, useSyncExternalStore } from 'react';

let busy = 0;
const listeners = new Set(), tell = () => listeners.forEach((l) => l());
const subscribe = (l) => { listeners.add(l); return () => listeners.delete(l); };

// Says that this part of the screen is busy for as long as `on` holds.
export function useBusy(on) {
  useEffect(() => {
    if (!on) return undefined;
    busy++; tell();
    return () => { busy--; tell(); };
  }, [on]);
}
// The tour is showing the controls of a lesson: then the lesson behind it does not begin to read.
let touring = false;
export const setTouring = (on) => { if (touring !== on) { touring = on; tell(); } };
export const useTouring = () => useSyncExternalStore(subscribe, () => touring, () => false);
// Which part of that lesson the tour shows: its ideas, or its quiz for the buttons there.
let tourTab = 'ideas';
export const setTourTab = (tab) => { if (tourTab !== tab) { tourTab = tab; tell(); } };
export const useTourTab = () => useSyncExternalStore(subscribe, () => tourTab, () => 'ideas');
// The tour is showing the controls of the home screen: then the home screen shows its first page, from the top.
let guiding = false;
export const setGuiding = (on) => { if (guiding !== on) { guiding = on; tell(); } };
export const useGuiding = () => useSyncExternalStore(subscribe, () => guiding, () => false);
export const useCalm = () => useSyncExternalStore(subscribe, () => busy === 0, () => true);
