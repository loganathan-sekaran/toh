// Goes through one correction of a model part by part, so that it can be watched. `see(model)` says what the model looks like now, and
// what there is to say: { say: [a sentence for each part], layers, wires, done? }. The model itself knows nothing of it.
//   sim.round  what is shown      sim.part  how far into it, from 0
// Most models are shown before their correction, and the last part is the correction itself. With `see.early` it is made at
// once, and the parts go through what it did: a game that was played, a question that was asked.
const lastOf = (sim) => (sim.round && sim.round.say ? sim.round.say.length : sim.parts || 7) - 1;
// Whether it stands in the middle of a correction.
const midway = (sim) => sim.part !== null && sim.part !== undefined && !!sim.round && sim.part < lastOf(sim);

// One part further. True when the correction is done.
function walk(sim, see) {
  if (!midway(sim)) {
    if (sim.finished) return true;
    if (see.early) sim.step();
    sim.round = see(sim); sim.part = 0;
    return false;
  }
  sim.part++;
  if (sim.part < lastOf(sim)) return false;
  if (!see.early) {
    const before = sim.round; sim.step();
    const now = see(sim);
    sim.round = { ...before, ...now, was: before, say: [...before.say.slice(0, -1), now.done ? now.done(before) : before.say[before.say.length - 1]] };
  }
  return true;
}
// Leaves a correction that was begun, for a whole one.
function leave(sim, see) { if (see && see.early && midway(sim)) { sim.part = lastOf(sim); return true; } sim.round = null; sim.part = null; return false; }

module.exports = { lastOf, leave, midway, walk };
