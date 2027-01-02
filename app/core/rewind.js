// Lets a training go back to any of its steps. From time to time the model is saved as it is. To get to a step, the nearest saved
// one before it is taken and the steps from there are made again. As the random numbers are saved too, they come out the same.
const MOST = 160; // saved models: beyond that every other one is dropped

// What never changes while a model trains, or belongs to the learner and not to the training. It is neither saved nor put back.
const STAYS = new Set(['settings', 'train', 'unseen', 'hard', 'examples', 'tests', 'real', 'seeds', 'sentences', 'vocab', 'id', 'points', 'map', 'average', 'notes', 'available', 'rare', 'shown', 'view', 'look', 'lookIn', 'slow']);
const GONE = new Set(['round', 'part', 'known']); // what is only shown, or worked out again when it is needed
const SHARED = new Set(['list', 'kept']); // lists whose entries are never changed: a copy of the list is enough

function copy(v, key) {
  if (v === null || typeof v !== 'object' || Object.isFrozen(v)) return v;
  if (ArrayBuffer.isView(v)) return v.slice();
  if (Array.isArray(v)) return SHARED.has(key) ? v.slice() : v.map((one) => copy(one));
  if (v instanceof Map) return new Map(v);
  if (v instanceof Set) return new Set(v);
  const out = Object.create(Object.getPrototypeOf(v));
  for (const name of Object.keys(v)) out[name] = copy(v[name], name);
  return out;
}
function save(sim) {
  const kept = {};
  for (const key of Object.keys(sim)) if (!STAYS.has(key) && !GONE.has(key) && typeof sim[key] !== 'function') kept[key] = copy(sim[key], key);
  return { kept, luck: sim.random ? sim.random.state : null };
}
// Puts it back into the same object, so that everything that looks at the model goes on looking at it.
function load(sim, { kept, luck }) {
  for (const key of Object.keys(sim)) if (!(key in kept) && !STAYS.has(key) && typeof sim[key] !== 'function') { if (GONE.has(key)) sim[key] = key === 'known' ? undefined : null; else delete sim[key]; }
  for (const key of Object.keys(kept)) sim[key] = copy(kept[key], key);
  if (luck !== null) sim.random.state = luck;
}

class Rewind {
  constructor(sim, steps) { this.sim = sim; this.every = Math.max(1, Math.round(steps / 80)); this.saved = new Map([[sim.steps, save(sim)]]); this.far = sim.steps; }
  // To be called after every step. `now` saves in any case: after a change that does not come from a step.
  note(now = false) {
    const { sim, saved } = this, at = sim.steps;
    if (now) { for (const key of [...saved.keys()]) if (key > at) saved.delete(key); this.far = at; }
    this.far = Math.max(this.far, at);
    if (!now && (saved.has(at) || at % this.every !== 0)) return;
    saved.set(at, save(sim));
    if (saved.size > MOST) { this.every *= 2; for (const key of [...saved.keys()]) if (key % this.every !== 0) saved.delete(key); }
  }
  // Goes to a step between the start and the furthest one so far.
  go(step) {
    const { sim } = this, to = Math.max(0, Math.min(this.far, step)), from = Math.max(...[...this.saved.keys()].filter((key) => key <= to));
    if (!(sim.steps <= to && sim.steps >= from && !sim.round)) load(sim, this.saved.get(from));
    while (sim.steps < to && !sim.finished) sim.step();
  }
}

module.exports = { Rewind, load, save };
