// Short ways to write the actors of a scene. See core/stage.js for what `more` can hold.
const model = (name, x, y, size, more) => ({ kind: 'model', name, x, y, size, ...more });   // `size` is its longer side
const loop = (name, x, y, size, more) => ({ kind: 'loop', name, x, y, size, ...more });     // moves by itself
const pico = (name, x, y, size, more) => ({ kind: 'pico', name, x, y, size, ...more });     // one of Pico's poses
const text = (words, x, y, more) => ({ kind: 'text', text: words, x, y, size: 5, ...more });
const chip = (words, x, y, more) => ({ kind: 'chip', text: words, x, y, size: 4.6, ...more }); // words on a coloured card: `tone`
const bar = (x, y, w, h, more) => ({ kind: 'bar', x, y, w, h, ...more });                   // fills up by `v`; `up` for a standing bar
const dot = (x, y, tone, more) => ({ kind: 'dot', x, y, size: 4, tone, ...more });
const arrow = (x, y, length, more) => ({ kind: 'arrow', x, y, length, ...more });           // points right, turned by `turn`
const panel = (x, y, w, h, more) => ({ kind: 'panel', x, y, w, h, ...more });                   // `hollow` for a frame around something
const grid = (rows, x, y, size, more) => ({ kind: 'grid', rows, x, y, size, ...more });     // squares of ink, or their numbers with `numbers`

module.exports = { arrow, bar, chip, dot, grid, loop, model, panel, pico, text };
