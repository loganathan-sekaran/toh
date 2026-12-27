// Pages side by side (see Pager.js): which page to go to, and when a touch is a swipe to the side.

// The page `by` pages on from page `at` of `count`, never past either end.
const step = (at, by, count) => Math.max(0, Math.min(count - 1, at + by));

// A finger that has moved by (dx, dy) is swiping sideways, not scrolling the page or only tapping.
const sideways = (dx, dy) => Math.abs(dx) > 28 && Math.abs(dx) > 2.4 * Math.abs(dy);

// How many pages to move when the finger is lifted after (dx): one on for a swipe to the left, one
// back for a swipe to the right, none for a short one.
const swiped = (dx) => (Math.abs(dx) > 60 ? (dx < 0 ? 1 : -1) : 0);

module.exports = { sideways, step, swiped };
