// A wish for one part of a lesson, made somewhere else: the menu of a finished lesson asks its quiz for
// the deep dive. The part may not be drawn yet, so the wish waits for it.
const waiting = {}, listeners = new Set();
export const ask = (lesson, what) => { waiting[lesson] = what; listeners.forEach((tell) => tell()); };
// What was asked of this lesson, taken once.
export const taken = (lesson) => { const what = waiting[lesson]; delete waiting[lesson]; return what; };
export const onAsk = (tell) => { listeners.add(tell); return () => listeners.delete(tell); };
