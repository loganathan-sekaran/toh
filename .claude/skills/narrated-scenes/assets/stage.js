// The stage of the lessons: which things are to be seen while a sentence is spoken, and where.
// A scene is a list of actors, made with scenes/kit.js. Nothing here draws. See Stage.js for that.
//
// The stage is 100 wide and 60 high, with 0, 0 at the top left. An actor stands with its middle at x, y.
//   on    the word in the sentence at which it comes in. Left out, it is there from the start
//   off   the word at which it goes
//   go    changes on the way: [[word, { x, y, s, r, o, v, text }], ...]
//         s size (1 is as given), r turned by degrees, o how solid, v how full (bars), text new words,
//         hop how high it jumps on its way, beat a new number makes it swell once, to point to it
// A word can be written `cat#2` for the second time it is said. A number from 0 to 1 is a part of the
// sentence instead of a word.

// The sentences of a text as [start, end], cut in the same way as the shading of the caption.
const sentencesOf = (text) => [...text.matchAll(/\S.*?(?:[.!?]+["']?(?=\s|$)|$)/gs)].map((m) => [m.index, m.index + m[0].length]);

// Where in the sentence a cue is, or -1 when the sentence has no such word.
function cueAt(sentence, cue) {
  if (cue === undefined || cue === null) return 0;
  if (typeof cue === 'number') return Math.round(cue * sentence.length);
  const [word, nth = 1] = cue.split('#'), found = [...sentence.matchAll(/[\p{L}\p{N}'-]+/gu)].filter((m) => m[0].toLowerCase() === word.toLowerCase());
  return found[nth - 1] ? found[nth - 1].index : -1;
}

const START = { s: 1, r: 0, o: 1, v: 1 };

// The actors at `index` of the sentence, each with a key that stays the same from one sentence to
// the next, so that something in both scenes moves over instead of coming in again.
function actorsAt(scene, sentence, index) {
  const seen = {};
  return scene.map((actor) => {
    const name = actor.id || `${actor.kind}-${actor.name || actor.text || ''}`, nth = seen[name] = (seen[name] || 0) + 1;
    const state = { ...START, x: actor.x, y: actor.y, ...(actor.from || {}), text: actor.text };
    const reached = (cue) => { const at = cueAt(sentence, cue); return at === 0 || index >= at; };
    for (const [cue, change] of actor.go || []) if (index >= cueAt(sentence, cue)) Object.assign(state, change);
    const here = reached(actor.on) && !(actor.off !== undefined && index >= cueAt(sentence, actor.off));
    return { key: `${name}-${nth}`, actor, state, here };
  });
}

// What to draw when one scene follows another. `before` is what was to be seen in the last one. It
// stays until the first thing of the new scene comes in, so the stage is never empty, and then leaves.
// Something in both scenes is the same thing, and moves over.
function between(before, now) {
  const later = new Set(now.map((a) => a.key)), old = new Set(before.map((a) => a.key));
  if (!now.some((a) => a.here)) return [...before, ...now.filter((a) => !old.has(a.key))];
  return [...before.filter((a) => !later.has(a.key)).map((a) => ({ ...a, here: false, gone: true })), ...now];
}

// What is wrong with a scene for this sentence, as a list of texts. Used by the tests.
function faults(scene, sentence, known) {
  const out = [];
  if (!scene.length) out.push('an empty stage');
  for (const actor of scene) {
    const who = actor.name || actor.text || actor.kind;
    for (const cue of [actor.on, actor.off, ...(actor.go || []).map((g) => g[0])]) if (cueAt(sentence, cue) < 0) out.push(`${who}: the sentence has no "${cue}"`);
    if (['model', 'loop', 'pico'].includes(actor.kind) && !known[actor.kind].includes(actor.name)) out.push(`no ${actor.kind} called ${actor.name}`);
    for (const { x = actor.x, y = actor.y } of [actor, actor.from || {}, ...(actor.go || []).map((g) => g[1])]) if (!(x >= -20 && x <= 120 && y >= -20 && y <= 80)) out.push(`${who}: stands at ${x}, ${y}`);
  }
  // the end of the sentence shows something
  if (!actorsAt(scene, sentence, sentence.length).some((a) => a.here && a.state.o > 0.5)) out.push('nothing is left at the end');
  return out;
}

module.exports = { actorsAt, between, cueAt, faults, sentencesOf };
