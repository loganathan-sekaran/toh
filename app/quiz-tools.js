// How a practice question is written down. See practice.js for what makes a good one.
// Every question has four choices: the right one, then three wrong ones, each with its reason. They are
// mixed when the question is asked, so the place of a choice here says nothing about A to D.
// The right choice must not stand out by its length: wrong ones are as long, and often longer.
const pick = (random, list) => list[Math.floor(random() * list.length)];
const between = (random, low, high) => low + Math.floor(random() * (high - low + 1));
const q = (idea, ask, right, rightWhy, ...wrong) => ({
  idea, ask, options: [{ text: right, right: true, why: rightWhy }, ...wrong.map(([text, why]) => ({ text, why }))],
});

// Marks a question, or the function that makes it, as one that says nothing new to people who know something
// already: 'maths' for a plain sum with percentages or shares, 'software' for the tools of programmers. Those
// who know it are asked the other questions (see `known` in path.js).
const plain = (known, question) => Object.assign(question, { known });

module.exports = { pick, between, plain, q };
