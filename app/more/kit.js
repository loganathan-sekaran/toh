// Short ways to write a lesson of more/. See around.js for one that is complete.
const { q } = require('../quiz-tools');

const idea = (term, say, picture, see) => ({ term, say, picture, ...(see ? { see } : {}) });
const flow = (boxes, note) => ({ kind: 'flow', boxes, note });
const bars = (labels, to, note, from = labels.map(() => 0.05)) => ({ kind: 'bars', labels, from, to, note });
const cards = (count, note) => ({ kind: 'cards', count, note });
const row = (items, note) => ({ kind: 'row', items, note });   // big pictures, one after another: for the young
// One more idea with its question, for the older classes (see classes/deeper.js).
const deep = (term, say, picture, ask, right, why, ...wrong) => ({ idea: idea(term, say, picture), quiz: q(term, ask, right, why, ...wrong) });

module.exports = { bars, cards, deep, flow, idea, q, row };
