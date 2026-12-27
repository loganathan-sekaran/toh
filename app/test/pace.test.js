const test = require('node:test');
const assert = require('node:assert');
const { follow, followAll, forget } = require('../core/pace');
const { CONCEPTS } = require('../concepts');
const { spotAt, stopsOf } = require('../core/voices');

const text = CONCEPTS.basics.map((k) => `${k.term}. ${k.say}`)[0], LETTER = 75;
// A voice that takes `slow` times the usual time, with a longer stop after each sentence. Returns when each word begins.
const spokenAt = (from, slow) => {
  let t = 0;
  return [...text.matchAll(/\S+/g)].filter((m) => m.index >= from).map((m) => { const at = t; t += (m[0].length + 1) * LETTER * slow + (/[.?!]$/.test(m[0]) ? 350 : 0); return [m.index, at, t]; });
};
// Reads from `from` and returns how far, in milliseconds, the place shown is ahead of the voice at worst, and behind.
function read({ from, slow, calls, until = Infinity }) {
  const f = follow({ text, from, letter: LETTER, voice: 'v' }), words = spokenAt(from, slow), total = Math.min(until, words[words.length - 1][2]);
  let ahead = 0, behind = 0, wrongSentence = 0, exact = 0, looked = 0, next = 0;
  f.start(0);
  for (let now = 0; now < total; now += 50) {
    while (next < words.length && calls && calls(words[next][1], next) <= now) { f.call(words[next][0] - from, now); next++; }
    const spot = f.at(now);
    if (!spot) continue;
    const saying = words.findIndex((w) => now < w[2]), shown = words.findIndex((w) => w[0] === spot.index);
    ahead = Math.max(ahead, words[shown][1] - now); behind = Math.max(behind, now - words[shown][2]);
    looked++; if (spot.exact) exact++;
    if (spotAt(text, spot.index).sentence[0] !== spotAt(text, words[saying][0]).sentence[0]) wrongSentence++;
  }
  f.end(total, total === words[words.length - 1][2]);
  return { ahead, behind, wrong: wrongSentence / looked, exact: exact / looked };
}
const honest = (at) => at, rush = (at, k) => 40 * k, half = (at) => at / 2;

test('calls at the right time are followed word by word', () => {
  forget();
  for (const slow of [0.7, 1, 1.4]) { forget(); const r = read({ from: 0, slow, calls: honest }); assert.ok(r.ahead <= 50 && r.behind <= 60 && r.exact > 0.97, JSON.stringify(r)); }
});

test('going back: calls that rush ahead no longer drag the marks to the end', () => {
  for (const calls of [rush, half]) for (const slow of [1, 1.35]) {
    forget();
    read({ from: 0, slow, calls: honest }); // the first time is right
    const back = text.indexOf('Most'), r = read({ from: back, slow, calls });
    assert.ok(r.ahead < 700 && r.behind < 700, `${calls === rush ? 'rush' : 'half'} ${slow}: ${JSON.stringify(r)}`);
    assert.ok(r.wrong < 0.06 && r.exact > 0.85, JSON.stringify(r));
  }
});

test('a rush right from the first time, and a voice that calls nothing, stay close enough', () => {
  for (const calls of [rush, null]) {
    forget();
    const first = read({ from: 0, slow: 1.3, calls }), second = read({ from: 0, slow: 1.3, calls });
    assert.ok(second.wrong < 0.12 && second.ahead < 2500, JSON.stringify(second));
    assert.ok(second.wrong <= first.wrong, 'it learns the pace of the voice');
  }
});

test('a stop in the middle remembers the words so far', () => {
  forget();
  read({ from: 0, slow: 1.2, calls: honest, until: 9000 });
  const r = read({ from: 0, slow: 1.2, calls: rush, until: 8000 });
  assert.ok(r.ahead < 700 && r.exact > 0.85, JSON.stringify(r));
});

test('said sentence by sentence, the place never leaves the sentence being said', () => {
  const idea = CONCEPTS.basics[0], stops = stopsOf(text, idea.say);
  for (const slow of [0.5, 1, 2.2]) for (const kind of ['none', 'rush', 'honest']) for (const from of [0, stops[2], text.indexOf(' ', stops[2]) + 1]) {
    forget();
    const f = followAll({ text, from, stops, letter: LETTER, voice: 'v' });
    assert.equal(f.says.map((s) => s.trim()).join(' '), text.slice(from).trim(), 'every word is said once');
    let now = 0, at = from;
    f.says.forEach((piece, k) => {
      f.start(k, now);
      const end = now + piece.length * LETTER * slow, sentence = spotAt(text, at).sentence[0], calls = [...piece.matchAll(/\S+/g)];
      let n = 0;
      for (; now < end; now += 50) {
        while (n < calls.length && kind !== 'none' && (kind === 'rush' || calls[n].index * LETTER * slow <= now - end + piece.length * LETTER * slow)) f.call(k, calls[n++].index, now);
        assert.equal(spotAt(text, f.at(now).index).sentence[0], sentence, `${kind} ${slow} piece ${k}`);
      }
      f.done(k, now); f.call(k, 0, now);
      now += 200; at = text.indexOf(f.says[k + 1], at + 1);
    });
  }
});

test('without usable calls, the marked word stays within a word or two of the voice', () => {
  for (const kind of ['none', 'rush']) {
    forget();
    const idea = CONCEPTS.basics[0], stops = stopsOf(text, idea.say);
    let looked = 0, near = 0;
    for (let round = 0; round < 2; round++) {
      const f = followAll({ text, from: 0, stops, letter: LETTER, voice: 'v' });
      let now = 0;
      f.says.forEach((piece, k) => {
        const words = [...piece.matchAll(/\S+/g)], ms = LETTER * 1.3;
        f.start(k, now);
        if (kind === 'rush') words.forEach((w, i) => f.call(k, w.index, now + 10 * i));
        const begun = now;
        for (; now < begun + piece.length * ms; now += 50) {
          const said = words.filter((w) => w.index * ms <= now - begun).length, start = text.indexOf(piece), shown = words.filter((w) => start + w.index <= f.at(now).index).length;
          if (round) { looked++; if (Math.abs(said - shown) <= 1) near++; }
        }
        now += 200; f.done(k, now);
      });
    }
    assert.ok(near / looked > 0.9, `${kind}: ${near / looked}`);
  }
});

test('a call that points at a space or into a word marks a whole word', () => {
  forget();
  const f = follow({ text: 'One two three', from: 0, letter: LETTER, voice: 'v' });
  f.start(0); f.call(0, 0);
  f.call(3, 400); assert.equal(f.at(400).index, 4);
  f.call(5, 450); assert.equal(f.at(450).index, 4);
  f.call(8, 900); assert.equal(f.at(900).index, 8);
});

test('after a sentence is done, the place is the next sentence', () => {
  forget();
  const idea = CONCEPTS.basics[0], stops = stopsOf(text, idea.say), f = followAll({ text, from: 0, stops, letter: LETTER, voice: 'v' });
  f.start(0, 0); f.done(0, 900);
  assert.equal(f.at(950).index, stops[1], 'between two sentences');
  f.start(1, 1000);
  assert.equal(spotAt(text, f.at(1600).index).sentence[0], stops[1]);
  const last = f.says.length - 1;
  for (let k = 1; k <= last; k++) { f.start(k, 1000 * k); f.done(k, 1000 * k + 900); }
  assert.equal(spotAt(text, f.at(99999).index).sentence[0], stops[stops.length - 1], 'after the last one it stays there');
});
