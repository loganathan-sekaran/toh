// Words of the trade that the explanations of the models use, each in one short sentence. Somebody who opens a model without
// having seen the ones before it finds them on the page where they come up for the first time.
const WORDS = [
  ['neuron', /\bneurons?\b/i, 'a tiny calculator: numbers times weights, added up'],
  ['network', /\bnetworks?\b/i, 'many neurons joined together, so that one feeds the next'],
  ['hidden unit', /\bhidden (units?|layers?)\b/i, 'a neuron in the middle, between input and output'],
  ['layer', /\blayers?\b/i, 'a row of neurons side by side'],
  ['weight', /\bweights?\b/i, 'how much one number counts for the next. Training changes it'],
  ['bias', /\bbias(es)?\b/i, 'a number that is added, whatever goes in. It is learned too'],
  ['label', /\blabels?\b/i, 'the right answer, written beside an example'],
  ['softmax', /\bsoftmax\b/i, 'a sum that turns scores into chances. Together they make 100 percent'],
  ['loss', /\bthe loss\b/i, 'one number for how wrong the model was. Smaller is better'],
  ['blame', /\bblamed?\b/i, 'its share in the error. The real name is gradient'],
  ['correction', /\bcorrections?\b/i, 'one small change of all learned numbers, a training step'],
];
// For each page the words that are new on it: [[word, what it means]].
function newWords(pages) {
  const known = new Set();
  return pages.map((page) => WORDS.filter(([word, find]) => !known.has(word) && find.test(page.say) && known.add(word)).map(([word, , means]) => [word, means]));
}
module.exports = { WORDS, newWords };
