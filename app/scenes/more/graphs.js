// Reading the graphs: one scene for each sentence. The graphs are drawn with lines, as they look in a tool.
const { arrow, bar, bars, chip, dot, line, loop, model, models, panel, text } = require('../kit');

// A line through points, put together from straight pieces.
const path = (points, tone, id, cue, more = {}) => points.slice(1).map(([x, y], i) => {
  const [a, b] = points[i], long = Math.hypot(x - a, y - b);
  return line((x + a) / 2, (y + b) / 2, long + 0.8, { id: `${id}${i}`, turn: (Math.atan2(y - b, x - a) * 180) / Math.PI, tone, thick: 1.5, on: cue, ...more });
});
const axes = (x, y, on) => [line(50, 47, 68, { id: 'ax', tone: 'grey', thick: 1, on }), line(16, 27, 40, { id: 'ay', turn: 90, tone: 'grey', thick: 1, on }), ...(x ? [text(x, 72, 52, { id: 'nx', size: 4.4 })] : []), ...(y ? [text(y, 24, 4, { id: 'ny', size: 4.4 })] : [])];
const down = [[18, 10], [26, 26], [36, 35], [50, 40], [66, 42], [82, 43]], near = [[18, 8], [26, 23], [36, 31], [50, 36], [66, 38], [82, 39]];
const up = [[18, 8], [26, 23], [36, 30], [50, 31], [66, 25], [82, 16]];
const legend = (cue) => [chip('training', 57, 9, { id: 'l1', tone: 'blue', size: 4, on: cue }), chip('validation', 83, 9, { id: 'l2', tone: 'orange', size: 4, on: cue })];
const hill = (middle, tone, id, cue, high = 30) => path([-16, -11, -7, -3.5, 0, 3.5, 7, 11, 16].map((d, i) => [middle + d, 46 - high * [0.02, 0.18, 0.5, 0.88, 1, 0.88, 0.5, 0.18, 0.02][i]]), tone, id, cue);
const falls = [[18, 8], [30, 16], [42, 28], [54, 37], [68, 43], [82, 45]], rises = [[18, 45], [30, 44], [42, 40], [54, 32], [68, 20], [82, 8]];
const roc = [[18, 46], [21, 28], [28, 16], [42, 10], [60, 8], [82, 7]], poor = [[18, 46], [30, 34], [46, 24], [64, 14], [82, 7]];
const cells = (cue, dark = []) => [0, 1, 2].flatMap((r) => [0, 1, 2].map((k) => panel(36 + 14 * k, 13 + 14 * r, 12.5, 12.5, { id: `p${r}${k}`, fill: true, tone: r === k ? 'blue' : dark.includes(`${r}${k}`) ? 'red' : 'grey', on: cue })));

module.exports = {
  // The parts of a graph
  'The title says what is shown.': [chip('Loss of the photo model', 50, 6, { tone: 'orange', size: 5, on: 'title' }), ...axes(), ...path(down.map(([x, y]) => [x, y + 3]), 'blue', 'd')],
  'The axis along the bottom and the axis at the side each have a name and a scale.': [line(50, 45, 68, { id: 'ax', tone: 'orange', thick: 1.4, on: 'bottom' }), line(16, 25, 40, { id: 'ay', turn: 90, tone: 'orange', thick: 1.4, on: 'side' }), text('epoch', 80, 39, { id: 'nx', size: 5, on: 'name' }), text('loss', 26, 6, { id: 'ny', size: 5, on: 'name' }), ...['0', '10', '20'].map((w, i) => text(w, 20 + 28 * i, 51, { id: `s${i}`, size: 4.4, on: 'scale' })), ...['1', '0'].map((w, i) => text(w, 10, 8 + 34 * i, { id: `v${i}`, size: 4.4, on: 'scale' }))],
  'The legend says which line is which.': [...axes(), ...path(down, 'blue', 'd'), ...path(near, 'orange', 'n'), ...legend('legend')],
  'Read all of these before you look at any line.': [model('eye', 24, 28, 28, { on: 'read' }), ...['title', 'axes', 'legend'].map((w, i) => chip(w, 66, 12 + 16 * i, { id: `w${i}`, tone: 'orange', size: 5.4, on: 'these' }))],
  // The loss curve
  'Along the bottom run the epochs, and upwards runs the loss.': [arrow(50, 46, 66, { id: 'a', tone: 'navy', on: 'bottom' }), arrow(18, 26, 38, { id: 'b', turn: -90, tone: 'navy', on: 'upwards' }), chip('epochs', 74, 39, { tone: 'blue', size: 5, on: 'epochs' }), chip('loss', 32, 10, { tone: 'red', size: 5, on: 'loss' })],
  'One line is for training, the other for validation.': [...axes('epochs', 'loss'), ...path(down, 'blue', 'd', 'training'), ...path(near, 'orange', 'n', 'validation'), ...legend('validation')],
  'In a good training both lines fall steeply at first.': [...axes('epochs', 'loss'), ...path(down.slice(0, 3), 'blue', 'd', 'both'), ...path(near.slice(0, 3), 'orange', 'n', 'both'), arrow(46, 18, 14, { turn: 55, tone: 'green', on: 'steeply' })],
  'Then they slowly become flat, and stay close together.': [...axes('epochs', 'loss'), ...path(down, 'blue', 'd'), ...path(near, 'orange', 'n'), model('check', 74, 22, 17, { on: 'close' })],
  // What it warns of
  'If the validation line turns upwards while the training line falls, the model overfits: it learns by heart.': [...axes('epochs', 'loss'), ...path(down, 'blue', 'd'), ...path(up, 'orange', 'u', 'validation'), model('book', 60, 12, 15, { on: 'heart' })],
  'If both lines stay high and flat, it underfits: it learns too little.': [...axes('epochs', 'loss'), ...path([[18, 9], [40, 13], [82, 14]], 'orange', 'u', 'both'), ...path([[18, 12], [40, 17], [82, 18]], 'blue', 'd', 'both'), model('snail', 56, 33, 20, { on: 'little' })],
  'If a line jumps like the teeth of a saw, the learning rate is too large.': [...axes('epochs', 'loss'), ...path([[18, 14], [25, 36], [32, 12], [39, 38], [46, 10], [53, 34], [60, 9]], 'red', 's', 'jumps'), model('knob', 78, 24, 22, { on: 'rate' })],
  // The table in colours
  'A confusion matrix is often drawn in colours.': cells('colours', ['01']),
  'Each row is what is true, and each column is what the model said.': [...cells(), arrow(18, 27, 14, { id: 'r', tone: 'orange', on: 'row' }), text('true', 14, 20, { size: 4.6, on: 'true' }), text('said', 80, 14, { size: 4.6, on: 'said' }), arrow(80, 28, 16, { id: 'c', turn: 90, tone: 'orange', on: 'column' })],
  'The right answers lie on the diagonal, from the top left to the bottom right.': [...cells(), line(50, 27, 58, { turn: 45, tone: 'green', thick: 1.6, on: 'diagonal' })],
  'A dark field beside it shows two answers that get mixed up.': [...cells(undefined, ['21']), arrow(26, 41, 10, { tone: 'red', on: 'dark' }), model('question', 82, 28, 20, { on: 'mixed' })],
  // Two hills
  'Draw how often each score comes up, once for the yes cases and once for the no cases.': [...axes('score', 'how often'), ...hill(38, 'blue', 'n', 'no'), ...hill(64, 'orange', 'y', 'yes')],
  'You see two hills.': [...axes('score', 'how often'), ...hill(38, 'blue', 'n', 'two'), ...hill(64, 'orange', 'y', 'two'), text('no', 30, 12, { size: 5, on: 'hills' }), text('yes', 74, 12, { size: 5, on: 'hills' })],
  'The further apart they stand, the better the model.': [...axes('score'), ...hill(34, 'blue', 'n'), ...hill(66, 'orange', 'y'), arrow(38, 8, 14, { id: 'a', turn: 180, tone: 'green', on: 'apart' }), arrow(62, 8, 14, { id: 'b', tone: 'green', on: 'apart' })],
  'Where they overlap, it makes mistakes.': [...axes('score'), ...hill(42, 'blue', 'n'), ...hill(58, 'orange', 'y'), model('cross', 50, 38, 12, { on: 'mistakes' })],
  'The threshold is an upright line between them.': [...axes('score'), ...hill(37, 'blue', 'n'), ...hill(65, 'orange', 'y'), line(51, 26, 42, { id: 'cut', turn: 90, tone: 'navy', thick: 1.8, on: 'upright' })],
  // Two rates that cross
  'Now the threshold runs along the bottom.': [arrow(50, 44, 66, { tone: 'navy', on: 'bottom' }), chip('threshold', 50, 28, { tone: 'navy', size: 6, on: 'threshold' }), text('0', 18, 51, { size: 5 }), text('1', 82, 51, { id: 'one', size: 5 })],
  'The false positive rate falls from left to right, and the false negative rate rises.': [...axes('threshold', 'rate'), ...path(falls, 'red', 'f', 'falls'), ...path(rises, 'orange', 'r', 'rises')],
  'Where the two lines cross lies the equal error rate.': [...axes('threshold', 'rate'), ...path(falls, 'red', 'f'), ...path(rises, 'orange', 'r'), dot(51, 35, 'purple', { size: 7, on: 'cross' }), chip('EER', 51, 20, { tone: 'purple', size: 5.4, on: 'equal' })],
  'Go further right for fewer false alarms, and further left for fewer misses.': [...axes('threshold', 'rate'), ...path(falls, 'red', 'f'), ...path(rises, 'orange', 'r'), arrow(66, 30, 12, { id: 'a', tone: 'green', on: 'right' }), arrow(34, 30, 12, { id: 'b', turn: 180, tone: 'green', on: 'left' })],
  // Reading the ROC curve
  'Both axes run from zero to one.': [...axes(), ...[['0', 14, 52], ['1', 87, 47], ['1', 11, 9]].map(([w, x, y], i) => chip(w, x, y, { id: `z${i}`, tone: 'orange', size: 4.6, on: i ? 'one' : 'zero' }))],
  'In the bottom left corner the model says no to everything, and in the top right corner yes to everything.': [...axes(), ...path(roc, 'green', 'r'), dot(18, 46, 'blue', { id: 'a', size: 6, on: 'left' }), chip('always no', 36, 40, { tone: 'blue', size: 4.6, on: 'no' }), dot(82, 7, 'orange', { id: 'b', size: 6, on: 'right' }), chip('always yes', 78, 18, { tone: 'orange', size: 4.6, on: 'yes' })],
  'Look how close the line comes to the top left corner.': [...axes(), ...path(roc, 'green', 'r'), model('gold_star', 20, 9, 10, { on: 'corner' }), arrow(40, 26, 18, { turn: 218, tone: 'orange', on: 'close' })],
  'If two lines cross, neither model is better everywhere.': [...axes(), ...path([[18, 46], [22, 26], [36, 20], [58, 16], [82, 7]], 'blue', 'a', 'two'), ...path([[18, 46], [30, 34], [40, 17], [58, 9], [82, 7]], 'orange', 'b', 'lines'), model('scales', 70, 32, 20, { on: 'neither' })],
  // Precision against recall
  'Here recall runs along the bottom, and precision upwards.': [arrow(50, 46, 66, { id: 'a', tone: 'navy', on: 'bottom' }), arrow(18, 26, 38, { id: 'b', turn: -90, tone: 'navy', on: 'upwards' }), chip('recall', 74, 39, { tone: 'blue', size: 5, on: 'recall' }), chip('precision', 36, 10, { tone: 'teal', size: 5, on: 'precision' })],
  'A good line stays high for a long time, and falls only near the right side.': [...axes('recall', 'precision'), ...path([[18, 9], [38, 10], [58, 13], [70, 20], [77, 30], [82, 43]], 'green', 'g', 'stays')],
  'When yes is rare, look at this graph as well as the ROC curve, because it shows how many alarms are false.': [...[0, 1, 2, 3, 4, 5, 6].map((i) => dot(12 + 8 * i, 28, i === 3 ? 'orange' : 'grey', { id: `r${i}`, size: 5.4, on: 'rare' })), loop('bell', 82, 28, 28, { on: 'alarms' })],
  // Working with a graph
  'Most tools let you touch a graph.': [...axes(), ...path(down, 'blue', 'd'), model('laptop', 82, 22, 24, { on: 'tools' })],
  'Point at a place to read its values.': [...axes(), ...path(down, 'blue', 'd'), line(50, 27, 40, { id: 'cut', turn: 90, tone: 'orange', thick: 1.2, on: 'point' }), dot(50, 40, 'orange', { size: 6, on: 'place' }), chip('epoch 12: 0.21', 70, 22, { tone: 'orange', size: 4.8, on: 'values' })],
  'Switch lines off in the legend, so that you see the others better.': [...axes(), ...path(down, 'blue', 'd'), ...path(near, 'orange', 'n', undefined, { go: [['off', { o: 0.12 }]] }), chip('training', 57, 9, { id: 'l1', tone: 'blue', size: 4 }), chip('validation', 83, 9, { id: 'l2', tone: 'orange', size: 4, go: [['off', { o: 0.3 }]] })],
  'Zoom into the part that matters.': [...axes(), ...path(up, 'orange', 'u'), model('glass', 52, 30, 26, { on: 'zoom' })],
  'Smoothing calms a jumpy line, but look at the raw line as well.': [...axes(), ...path([[18, 10], [26, 32], [34, 18], [42, 37], [50, 27], [58, 42], [66, 33], [74, 43], [82, 38]], 'grey', 'j'), ...path([[18, 14], [34, 25], [50, 33], [66, 38], [82, 41]], 'blue', 's', 'smoothing')],
  // Graphs that mislead
  'Check where the axis at the side begins.': [...axes(), chip('90', 9, 45, { tone: 'red', size: 5, on: 'begins' }), model('glass', 40, 28, 28, { on: 'check' }), arrow(24, 40, 12, { turn: 160, tone: 'orange', on: 'side' })],
  'If it begins at ninety, a step from ninety one to ninety three looks like a mountain.': [text('90', 9, 45, { size: 5, on: 'ninety' }), ...axes(), ...path([[20, 44], [38, 40], [54, 22], [70, 10], [82, 8]], 'red', 'm', 'mountain'), text('91', 22, 36, { size: 5, on: 'ninety#2' }), text('93', 91, 8, { size: 5, on: 'three' })],
  'Compare two graphs only when their scales are the same.': [...bars([['0 to 100', 0.92, 'two', 'teal']], 24, 24, 20, 32, 14), text('=', 50, 24, { size: 10, on: 'same' }), ...bars([['0 to 100 ', 0.88, 'graphs', 'orange']], 76, 24, 20, 32, 14).map((x) => ({ ...x, id: `${x.id || 't'}b` }))],
  'And ask how many cases there were, because with twenty cases a line jumps by chance.': [...axes(), ...path([[18, 34], [28, 18], [38, 38], [48, 22], [58, 36]], 'orange', 'j', 'jumps'), loop('dice', 78, 26, 26, { on: 'chance' })],
  // Scales by powers
  'Some axes do not go up in equal steps, but in powers of ten, from one thousandth to one hundredth to one tenth.': [line(24, 28, 44, { id: 'ay', turn: 90, tone: 'navy', thick: 1.2 }), ...[['0.001', 46, 'thousandth'], ['0.01', 32, 'hundredth'], ['0.1', 18, 'tenth']].map(([w, y, on], i) => chip(w, 44, y, { id: `p${i}`, tone: ['blue', 'teal', 'orange'][i], size: 5.4, on })), text('× 10', 70, 25, { id: 'x1', size: 6, on: 'powers' }), text('× 10', 70, 39, { id: 'x2', size: 6, on: 'powers' })],
  'This is a logarithmic scale.': [...['1', '10', '100', '1,000'].map((w, i) => chip(w, 16 + 23 * i, 24, { id: `k${i}`, tone: 'blue', size: 5.4 })), line(50, 36, 76, { tone: 'navy', thick: 1.2 }), chip('logarithmic scale', 50, 48, { id: 'tag', tone: 'navy', size: 5.4, on: 'logarithmic', how: 'up' })],
  'It shows very small and large values in one graph.': [dot(26, 30, 'blue', { size: 4, on: 'small' }), text('0.0001', 26, 42, { size: 5, on: 'small' }), dot(70, 26, 'orange', { id: 'big', size: 20, on: 'large' }), text('10,000', 70, 46, { id: 'tb', size: 5, on: 'large' })],
  'Equal distances mean equal factors, so a straight line down means that the loss is halved again and again.': [...axes('epochs', 'loss'), ...path([[18, 8], [82, 44]], 'blue', 'd', 'straight'), ...['÷ 2', '÷ 2', '÷ 2'].map((w, i) => text(w, 42 + 17 * i, 14 + 9 * i, { id: `h${i}`, size: 5, on: 'halved' }))],
  // Is the chance honest?
  'Take all the cases where the model said seventy percent.': [loop('machine', 26, 30, 38), chip('70%', 70, 28, { tone: 'blue', size: 12, on: 'seventy' })],
  'If about seventy percent of them really are a yes, its chances are honest.': [...Array.from({ length: 10 }, (_, i) => dot(14 + 7 * i, 26, i < 7 ? 'orange' : 'grey', { id: `c${i}`, size: 5.6, on: i < 7 ? 'seventy' : 'them' })), model('check', 90, 26, 14, { on: 'honest' }), text('7 of 10', 45, 42, { size: 5.4, on: 'really' })],
  'Draw this for every chance, and a good model lies on the diagonal.': [...axes('it said', 'it was'), line(50, 27, 74, { id: 'dg', turn: -31, tone: 'green', thick: 1.5, on: 'diagonal' }), ...[[28, 40], [40, 33], [52, 25], [64, 19], [76, 11]].map(([x, y], i) => dot(x, y, 'blue', { id: `d${i}`, size: 5, on: 'every' }))],
  'This is a calibration curve.': [...axes('it said', 'it was'), ...path([[18, 46], [40, 36], [62, 22], [82, 8]], 'blue', 'c'), chip('calibration curve', 62, 40, { id: 'tag', tone: 'navy', size: 5, on: 'calibration' })],
  'Below the diagonal the model is too sure of itself.': [...axes('it said', 'it was'), line(50, 27, 74, { id: 'dg', turn: -31, tone: 'grey', thick: 1 }), ...path([[18, 46], [40, 43], [62, 36], [82, 22]], 'red', 'c', 'below')],
};
