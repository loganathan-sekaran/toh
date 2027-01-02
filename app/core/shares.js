// How the examples of one correction come together in one weight. Every example gives the weight a share of the blame. They are
// added up and divided by how many there are: that average is the gradient, and the weight moves against it. A model writes it
// down only when somebody watches the correction (`tell`), and learns in the same way whether it does or not.
//   const book = open(tell, weights);  book.add(blame) after each example;  this.told = book.close(weights, { rate, times, by })
// `blame` is added up from example to example. `times` undoes a division that was already made in it, `by` is what the sum is divided by.
function open(tell, weights) {
  if (!tell) return { add() {}, close: () => null };
  const before = Array.from(weights), sums = [];
  return {
    add(blame) { sums.push(Array.from(blame)); },
    // The weight with the largest average is the one that is shown.
    close(after, { rate, by, times = 1 }) {
      if (!sums.length) return null;
      const last = sums[sums.length - 1]; let at = 0;
      for (let i = 1; i < last.length; i++) if (Math.abs(last[i]) > Math.abs(last[at])) at = i;
      return { shares: sums.map((sum, k) => times * (sum[at] - (k ? sums[k - 1][at] : 0))), by, average: times * last[at] / by, before: before[at], after: after[at], rate };
    },
  };
}

// The same as sums that can be worked out again with the numbers as they are written: { parts, total, average }.
function written({ shares, by, average }) {
  let places = 2;
  while (places < 4 && Math.abs(average) < 10 ** (1 - places)) places++; // two digits of the average can be read, if that is possible at all
  if (shares.length > 30) places++; // with so many, what is rounded away would add up
  const write = (v) => { const t = v.toFixed(places); return Number(t) === 0 ? (0).toFixed(places) : t; }, parts = shares.map(write), total = write(parts.reduce((sum, v) => sum + Number(v), 0));
  return { parts, total, average: write(Number.isFinite(average) ? Number(total) / by : average) };
}

// What the examples of each lesson are called, and how its weights are moved: plain gradient descent, Adam, or only its pace.
const KINDS = { boundary: ['dot', 'dots'], flowers: ['flower', 'flowers'], digits: ['picture', 'pictures', 'plain'], squeeze: ['picture', 'pictures'], letters: ['word', 'words'], meanings: ['word', 'words', 'pace'], mood: ['sentence', 'sentences', 'plain'], attention: ['example', 'examples', 'pace'], gan: ['dot', 'dots'], diffusion: ['dot', 'dots'], nextword: ['place in the text', 'places in the text'] };
const kindOf = (lesson) => { const [one, many, way = 'adam'] = KINDS[lesson] || ['example', 'examples']; return { one, many, way }; };
// The same model can hold it in different places.
const toldOf = (sim) => (sim.net || sim.detective || sim.model || sim).told || null;

module.exports = { KINDS, kindOf, open, toldOf, written };
