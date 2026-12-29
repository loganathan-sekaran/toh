// How one screen gives way to another. Each move has the direction it goes in, so that the way through the
// app can be felt: what lies deeper comes from the right or grows, what one goes back to comes from the
// left, and a result pops up. With each goes a short sound of the same kind (see sounds.js).
//   x      how far to the side it begins, as a share of the width: from the right when it is above 0
//   y      how far down it begins, in points
//   scale  how large it begins
//   ms     how long it takes, always well under half a second. `spring` lets it swing a little past its place
const MOVES = {
  open: { x: 0.4, y: 0, scale: 1, ms: 280, sound: 'open' }, // a page opens: Settings, Progress
  close: { x: -0.4, y: 0, scale: 1, ms: 260, sound: 'back' }, // back to where one came from
  dive: { x: 0, y: 0, scale: 0.84, ms: 320, sound: 'dive' }, // into a lesson or a lab
  forward: { x: 0.35, y: 0, scale: 1, ms: 240, sound: 'slide' }, // to a tab on the right
  backward: { x: -0.35, y: 0, scale: 1, ms: 240, sound: 'slide' }, // to a tab on the left
  turn: { x: 0.6, y: 0, scale: 1, ms: 260, sound: 'turn' }, // the next question or card, like a page of a book
  unturn: { x: -0.6, y: 0, scale: 1, ms: 260, sound: 'turn' }, // the one before
  retry: { x: -0.6, y: 0, scale: 1, ms: 320, sound: 'retry' }, // the missed ones once more: back to the beginning
  reveal: { x: 0, y: 0, scale: 0.7, ms: 420, spring: true, sound: null }, // a result, which brings a tune of its own
  rise: { x: 0, y: 60, scale: 1, ms: 300, sound: 'rise' }, // what comes next, from below
};
// From one place in a row to another: to the right or to the left. Null where nothing changes.
const between = (from, to) => (to === from ? null : to > from ? 'forward' : 'backward');
// How a result sounds: a perfect one, one that is enough, and one to try again.
const resultSound = (perfect, enough) => (perfect ? 'perfect' : enough ? 'pass' : 'again');

module.exports = { MOVES, between, resultSound };
