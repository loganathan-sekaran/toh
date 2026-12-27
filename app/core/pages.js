// Pages side by side (see Pager.js): which page to go to, and when a touch is a swipe to the side.

// The page `by` pages on from page `at` of `count`, never past either end.
const step = (at, by, count) => Math.max(0, Math.min(count - 1, at + by));

// A finger that has moved by (dx, dy) is swiping sideways, not scrolling the page or only tapping.
const sideways = (dx, dy) => Math.abs(dx) > 28 && Math.abs(dx) > 2.4 * Math.abs(dy);

// How many pages to move when the finger is lifted after (dx): one on for a swipe to the left, one
// back for a swipe to the right, none for a short one.
const swiped = (dx) => (Math.abs(dx) > 60 ? (dx < 0 ? 1 : -1) : 0);

// Which part of a long page the reader is in: the last one whose top has passed the upper edge of what
// is shown. `tops` is [[key, top], ...] in any order, `y` how far the page is scrolled. Until the first
// part is reached it is the first one. `ahead` lets a part count a little before it touches the edge.
function partAt(tops, y, ahead = 24) {
  const sorted = tops.slice().sort((a, b) => a[1] - b[1]);
  let found = sorted.length ? sorted[0][0] : null;
  for (const [key, top] of sorted) if (top <= y + ahead) found = key;
  return found;
}

module.exports = { partAt, sideways, step, swiped };
