// Short ways to write the actors of a scene. See core/stage.js for what `more` can hold.
const model = (name, x, y, size, more) => ({ kind: 'model', name, x, y, size, ...more });   // `size` is its longer side
const loop = (name, x, y, size, more) => ({ kind: 'loop', name, x, y, size, ...more });     // moves by itself
const pico = (name, x, y, size, more) => ({ kind: 'pico', name, x, y, size, ...more });     // one of Pico's poses
const text = (words, x, y, more) => ({ kind: 'text', text: words, x, y, size: 5, ...more });
const chip = (words, x, y, more) => ({ kind: 'chip', text: words, x, y, size: 4.6, ...more }); // words on a coloured card: `tone`
const bar = (x, y, w, h, more) => ({ kind: 'bar', x, y, w, h, ...more });                   // fills up by `v`; `up` for a standing bar
const dot = (x, y, tone, more) => ({ kind: 'dot', x, y, size: 4, tone, ...more });
const arrow = (x, y, length, more) => ({ kind: 'arrow', x, y, length, ...more });           // points right, turned by `turn`
const line = (x, y, length, more) => ({ kind: 'line', x, y, length, ...more });             // the same without its head: `thick`
const panel = (x, y, w, h, more) => ({ kind: 'panel', x, y, w, h, ...more });                   // `hollow` for a frame around something
const grid = (rows, x, y, size, more) => ({ kind: 'grid', rows, x, y, size, ...more });     // squares of ink, or their numbers with `numbers`

// Several at once. They give a list, to be spread into the scene with `...`
// chips next to each other, `gap` apart: [[words, cue, more], ...]
const chips = (list, x, y, gap, more) => list.map(([words, on, own], i) => chip(words, x + gap * i, y, { on, ...more, ...own }));
// models next to each other: [[name, cue, more], ...]
const models = (list, x, y, gap, size, more) => list.map(([name, on, own], i) => model(name, x + gap * i, y, size, { id: `${name}${i}`, on, ...more, ...own }));
// standing bars with a name below: [[name, how full, cue, tone, more], ...]
const bars = (list, x, y, gap, h = 30, w = 9) => list.flatMap(([name, v, on, tone = 'teal', own], i) => [
  bar(x + gap * i, y, w, h, { id: `bar${i}`, up: true, tone, on, from: { v }, ...own }), text(name, x + gap * i, y + h / 2 + 4.5, { size: 3.8, on })]);
// a cloud of dots: [[x, y], ...]
const cloud = (tone, places, id, more) => places.map(([x, y], i) => dot(x, y, tone, { id: `${id}${i}`, ...more }));

module.exports = { arrow, bar, bars, chip, chips, cloud, dot, grid, line, loop, model, models, panel, pico, text };
