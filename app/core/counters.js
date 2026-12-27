// The counters at the top of the screen: days in a row, points, stars and badges.

// How much a counter grew. A counter that fell, or that is shown for the first time, did not grow.
const gainOf = (before, now) => (typeof before === 'number' && typeof now === 'number' && now > before ? now - before : 0);

// The numbers a counter shows on its way from one value to the next, the last one being the new
// value: at most `steps` of them, each larger than the one before.
function countUp(from, to, steps = 8) {
  if (!(to > from)) return [to];
  const n = Math.max(1, Math.min(steps, to - from)), out = [];
  for (let k = 1; k <= n; k++) out.push(Math.round(from + ((to - from) * k) / n));
  return out;
}

// A number short enough for a narrow place: 950, 1.2k, 12k, 3.4m.
function shortOf(n) {
  const cut = (v, unit) => `${v >= 100 ? Math.floor(v) : Math.floor(v * 10) / 10}${unit}`.replace('.0', '');
  return n >= 1e6 ? cut(n / 1e6, 'm') : n >= 1e4 ? cut(n / 1e3, 'k') : n >= 1000 ? cut(n / 1e3, 'k') : String(n);
}

// What a screen reader says for each counter.
const saidOf = {
  streak: (n) => (n === 0 ? 'No streak yet' : `${n} ${n === 1 ? 'day' : 'days'} in a row`),
  points: (n) => `${n} ${n === 1 ? 'point' : 'points'}`,
  stars: (n) => `${n} ${n === 1 ? 'star' : 'stars'}`,
  badges: (n) => `${n} ${n === 1 ? 'badge' : 'badges'}`,
};

module.exports = { countUp, gainOf, saidOf, shortOf };
