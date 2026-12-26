// How a practice question is written down. See practice.js for what makes a good one.
const pick = (random, list) => list[Math.floor(random() * list.length)];
const between = (random, low, high) => low + Math.floor(random() * (high - low + 1));
const q = (idea, ask, right, rightWhy, ...wrong) => ({
  idea, ask, options: [{ text: right, right: true, why: rightWhy }, ...wrong.map(([text, why]) => ({ text, why }))],
});

module.exports = { pick, between, q };
