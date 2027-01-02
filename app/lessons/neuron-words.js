// What is said about each part of a correction, and how its numbers are written.
const short = (v) => (!Number.isFinite(v) || Math.abs(v) >= 1e4 ? 'huge' : Math.abs(v) >= 100 ? String(Math.round(v)) : (Math.abs(v) < 0.005 ? 0 : v).toFixed(2));
// A total is written with its places, however large: the average is worked out from it.
const whole = (v) => (Math.abs(v) < 1e4 ? v.toFixed(2) : 'huge');
const thousand = (v) => (!Number.isFinite(v) || Math.abs(v) >= 1e3 ? 'far too much' : `${Math.round(Math.abs(v) * 100)} thousand`);
const NAMES = ['A house goes in', 'The weight works', 'The output', 'The error', 'The error goes back', 'All houses together', 'The numbers change'];

// One or two sentences for a part, short enough for the four lines beside Pico.
function sayPart(r, part) {
  if (part === 0) return `House ${r.at + 1} of ${r.all} goes in. Its size is ${short(r.x)}, which means ${Math.round(r.x * 100)} square metres.`;
  if (part === 1) return `Input times weight: ${short(r.x)} × ${short(r.w)} = ${short(r.weighed)}. The larger the weight, the more the size counts.`;
  if (part === 2) return `Plus the base, also called bias: ${short(r.weighed)} + ${short(r.b)} = ${short(r.guess)}. That is the output.`;
  if (part === 3) return `It was sold for ${short(r.y)}. The error is ${short(r.guess)} - ${short(r.y)} = ${short(r.error)}, so the guess is ${thousand(r.error)} too ${r.error > 0 ? 'high' : 'low'}.`;
  if (part === 4) return `The error goes back. The weight is to blame for error × size = ${short(r.blame.w)}, and the base for the error itself.`;
  if (part === 5) return r.n === 1 ? `Only this one house was drawn for the correction, so its blame is the average: ${short(r.slope.w)} for the weight.` : `Each of the ${r.n} houses gives its own blame. Added up that is ${whole(r.total.w)} for the weight. Divided by ${r.n}, the average is ${short(r.slope.w)}.`;
  return `Each moves against its blame, times the learning rate ${r.rate}. The line follows, and the average miss is now ${thousand(r.missAfter)}.`;
}

// The same correction as sums, one line for each step: [part, name, sum].
const sums = (r) => [
  [0, 'Input', `size = ${short(r.x)}`],
  [1, 'Times weight', `${short(r.x)} × ${short(r.w)} = ${short(r.weighed)}`],
  [2, 'Plus base (bias)', `${short(r.weighed)} + ${short(r.b)} = ${short(r.guess)}`],
  [3, 'Error', `${short(r.guess)} - ${short(r.y)} = ${short(r.error)}`],
  [4, 'Blame of the weight', `${short(r.error)} × ${short(r.x)} = ${short(r.blame.w)}`],
  [4, 'Blame of the base', short(r.error)],
  [5, 'Average for the weight', `${whole(r.total.w)} ÷ ${r.n} = ${short(r.slope.w)}`],
  [5, 'Average for the base', `${whole(r.total.b)} ÷ ${r.n} = ${short(r.slope.b)}`],
  [6, 'New weight', `${short(r.w)} - ${r.rate} × ${short(r.slope.w)} = ${short(r.after.w)}`],
  [6, 'New base', `${short(r.b)} - ${r.rate} × ${short(r.slope.b)} = ${short(r.after.b)}`],
];

module.exports = { NAMES, sayPart, short, sums, thousand, whole };
