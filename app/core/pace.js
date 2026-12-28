// Which word is being said now? The device calls out each word, but not always at the right time:
// when a voice reads something for the second time, some devices have the sound ready at once and
// call out all its words in a rush, far ahead of the voice. And some never call out any. So each
// call is checked against the clock. If the calls run ahead they are not believed, and the place is
// worked out from how long the same words took before, or from the pace of the voice.
const paces = {}, spans = {}; // milliseconds a letter for each voice and speed, and for each word of a text
const forget = () => { for (const all of [paces, spans]) for (const key of Object.keys(all)) delete all[key]; };
const TAIL = 200; // the silence at the end of a piece
const SLACK = 500; // how far ahead a call may be before it counts as early
const LEAD = 120; // a voice is heard a moment after the device says that it began
const STALL = 2.5, LATE = 400; // a word may take this many times its usual length, and this much more, before its call counts as missing

// Follows one reading of `text` from the letter `from`. `letter` is the usual time for a letter.
// `voice` names the voice and its speed, which it learns the pace of. Times are in milliseconds.
const COMMA = 3; // a comma takes as long as three letters
function follow({ text, from, letter, voice }) {
  const key = `${voice}|${text}`, known = spans[key] || {}, pace = () => paces[voice] || letter;
  const words = [...text.matchAll(/\S+/g)].map((m) => m.index).filter((i) => i >= from), took = [];
  if (words[0] !== from) words.unshift(from);
  let began = null, heard = null, early = false, ended = false, last = null;
  const size = (a, b) => b - a + COMMA * (text.slice(a, b).match(/[,;:](?=\s)/g) || []).length;
  const length = (k) => { const end = k + 1 < words.length ? words[k + 1] : text.length; return known[words[k]] || size(words[k], end) * pace(); };
  return {
    start(now) { began = now; },
    get started() { return began !== null; },
    // The device calls out the word at `index`, counted from `from`.
    call(index, now) {
      if (began === null) began = now;
      if (early) return;
      // some calls point at the space or into the word
      const word = words.findIndex((w, k) => from + index < (k + 1 < words.length ? words[k + 1] - 1 : Infinity));
      const place = words[word], passed = now - began;
      let due = 0, sure = true;
      for (let k = 0; k < words.length && words[k] < place; k++) { due += length(k); sure = sure && known[words[k]] !== undefined; }
      // where the time of every word is known, a call can be judged closely
      if (due - passed > SLACK + (sure ? 0.1 : 0.38) * due) { early = true; return; }
      if (place === undefined || (heard && place < heard.place)) return; // a call that points nowhere, or back behind the last one
      heard = { place, at: now }; took.push([place, now]);
    },
    // The place now: { index, exact }. `exact` when the word is certain, and not just the sentence.
    // The place never goes back within one reading: a mark that jumped back and forth would be worse
    // than one that waits a moment for the voice.
    at(now) {
      const spot = this.guess(now);
      if (!spot) return last === null ? null : { index: last, exact: false };
      if (last !== null && spot.index < last) return { index: last, exact: false };
      last = spot.index;
      return spot;
    },
    guess(now) {
      if (began === null) return null;
      if (heard && !early) {
        // The device calls the words. Some call only a few of them, or stop: when the next call is long
        // overdue, the clock goes on from the last word that was called.
        const k = words.indexOf(heard.place);
        let left = now - heard.at - STALL * length(k) - LATE;
        if (left < 0 || k < 0) return { index: heard.place, exact: true };
        for (let n = k + 1; n < words.length; n++) { const time = length(n); if (left < time) return { index: words[n], exact: false }; left -= time; }
        return { index: words[words.length - 1], exact: false };
      }
      let left = now - began - LEAD, exact = early;
      if (!early && now - began < 500) return null; // give the first call a moment
      for (let k = 0; k < words.length; k++) {
        const time = length(k);
        exact = exact && known[words[k]] !== undefined;
        if (left < time) return { index: words[k], exact };
        left -= time;
      }
      return { index: words[words.length - 1], exact: false };
    },
    // The reading was stopped, or `done` when it came to its end. What it took is kept.
    end(now, done) {
      if (began === null || ended) return;
      ended = true;
      const passed = now - began - (done ? TAIL : 0), letters = done ? size(from, text.length) : heard && !early ? size(from, heard.place) : 0;
      if (letters > 24 && passed > 1200) paces[voice] = Math.min(letter * 2.5, Math.max(letter * 0.5, passed / letters));
      if (early || took.length < 2) return;
      if (Object.keys(spans).length > 60) delete spans[Object.keys(spans)[0]];
      const own = spans[key] = { ...known };
      for (let k = 0; k + 1 < took.length; k++) if (took[k + 1][0] > took[k][0]) own[took[k][0]] = Math.max(30, took[k + 1][1] - took[k][1]);
    },
  };
}

// The same for a text that is said one sentence at a time, each a piece of its own for the voice. The
// device says when it begins and ends a piece, so the place can never leave the sentence being said,
// whatever the calls within it are worth. `stops` are where the sentences begin.
function followAll({ text, from, stops, letter, voice }) {
  const starts = stops.filter((i, k) => k === stops.length - 1 || stops[k + 1] > from), pieces = starts.map((start, k) => {
    const words = text.slice(start, k + 1 < starts.length ? starts[k + 1] : text.length).trimEnd(), skip = Math.max(0, from - start);
    return { start, says: words.slice(skip), it: follow({ text: words, from: skip, letter, voice }) };
  });
  let now = -1, finished = -1;
  const turn = (k, time) => { if (k > now) { now = k; pieces[k].it.start(time); } };
  return {
    says: pieces.map((p) => p.says),
    start: turn,
    call(k, index, time) { if (k < now) return; turn(k, time); pieces[k].it.call(index, time); },
    // a sentence that was said to its end is not said again after a pause: the place is the next one
    done(k, time) { if (k === now) { pieces[k].it.end(time, true); finished = k; } },
    at(time) {
      if (now < 0) return null;
      if (finished === now && now + 1 < pieces.length) return { index: pieces[now + 1].start, exact: false };
      const { start, it } = pieces[now], spot = it.at(time);
      return spot ? { index: start + spot.index, exact: spot.exact } : { index: now ? start : from, exact: false };
    },
    stop(time) { if (now >= 0) pieces[now].it.end(time, false); },
  };
}

module.exports = { follow, followAll, forget };
