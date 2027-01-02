const { TEXTS, Tokens } = require('../core/tokens');
const { between, q } = require('../quiz-tools');

const one = (v) => v.toFixed(2);
module.exports = {
  key: 'tokens', name: 'Cutting text into pieces', level: 6, kind: 'Tokens', test: true,
  about: 'A chatbot reads neither letters nor words, but something in between. Watch the pieces grow.',
  steps: 100, stepName: 'join', most: (s) => s.pieces, speed: 1, go: 'Start joining', noLuck: true,
  create: (settings) => new Tokens(settings),
  defaults: { text: 'english', pieces: 100 },
  settings: [
    { key: 'text', name: 'Text to learn from', short: 'Text', options: { english: { name: TEXTS.english.name, about: TEXTS.english.about }, spanish: { name: TEXTS.spanish.name, about: TEXTS.spanish.about } } },
    { key: 'pieces', name: 'Joins allowed', short: 'Joins', values: [10, 20, 50, 100], help: 'Each join adds one new piece to the list. Real models allow tens of thousands.' },
  ],
  measures: [
    { key: 'same', name: 'Pieces for each word, same language', main: true, better: 'low', format: one, share: (v) => Math.min(1, v / 6), about: 'On two sentences it never saw. Fewer pieces means less to read. One piece a word would be the least.' },
    { key: 'other', name: 'Pieces for each word, the other language', better: 'low', format: one, share: (v) => Math.min(1, v / 6), about: 'The same for a language it did not learn from. That text falls into crumbs, so it costs more to read. This happens to real chatbots too.' },
    { key: 'list', name: 'Different pieces in its list', better: 'low', format: String, share: (v) => Math.min(1, v / 150), about: 'The letters it started with, and every piece it has made since. A longer list means shorter texts, but more to choose from at every step.' },
  ],
  status(sim) {
    if (!sim.last) return 'So far every letter is a piece of its own. The mark _ shows where a word begins.';
    const [a, b] = sim.last.pair;
    return `Join ${sim.steps}: "${a}" and "${b}" stood side by side ${sim.last.count} times, more than any other pair. Now "${a + b}" is one piece.`;
  },
  watch: 'Every colour change is a new piece. At first each letter stands alone. In each step it counts which two neighbours stand together most often, and glues that pair together everywhere. Common words soon become one piece. Rare ones stay in several.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Single letters', good: true, text: 'It can spell anything like this, but every text is as long as it can be.' };
    if (now.same < 2) return { name: 'Good pieces', good: true, text: 'Common words are one piece, and rare ones are built from a few. That is what real models aim for.' };
    return { name: 'Still small pieces', good: true, text: 'Texts are getting shorter. More joins will turn common words into single pieces.' };
  },
  ideas: [
    { term: 'What does a chatbot read?', say: 'A chatbot works with numbers, so text has to be cut into pieces, and every piece gets a number. These pieces are called tokens. A token is often a whole word, and sometimes only part of one.', picture: { kind: 'words', words: ['un', 'break', 'able'], weights: [0.4, 0.7, 0.4], tags: ['412', '1986', '77'], note: 'three tokens, three numbers' }, see: 'Test: type something and see how it is cut.' },
    { term: 'Why not whole words?', say: 'There are too many words, and new ones appear every day. With a fixed list of words, a new name or a typing mistake could not be read at all. Pieces can build any word.', picture: { kind: 'flow', boxes: ['new word', 'pieces', 'still readable'], note: 'nothing is unreadable' }, see: 'Test: type a word you have just made up.' },
    { term: 'Why not single letters?', say: 'With letters you can write everything, but a text becomes very long, and a single letter means almost nothing. The model would have to read five times as many steps to get to the point.', picture: { kind: 'bars', labels: ['letters', 'pieces', 'words'], from: [1, 1, 1], to: [0.95, 0.3, 0.2], note: 'how much there is to read' }, see: 'Scores: pieces for each word.' },
    { term: 'Join the most common pair', say: 'Start with letters. Count which two neighbours stand together most often, and join them into one piece. Say t and h stand together fifty times, more than any other two, so th becomes one piece. Count again, and join again. After many rounds, common words are whole. This is called byte pair encoding.', picture: { kind: 'flow', boxes: ['t h e', 'th e', 'the'], note: 'letters grow together' }, see: 'Watch: One step makes one join.' },
    { term: 'Blind to letters', say: 'Once strawberry is cut into pieces, the model sees piece numbers and no letters. That is why chatbots have trouble counting the letters in a word. It is not stupidity. They never saw them.', picture: { kind: 'words', words: ['straw', 'berry'], weights: [0.6, 0.6], tags: ['4032', '918'], note: 'where are the letters?' }, see: 'Test: type strawberry.' },
    { term: 'Some languages cost more', say: 'The pieces fit the texts they were learned from. A language that was rare in those texts is cut into crumbs. It then takes longer to read and to write, and costs more, for exactly the same message.', picture: { kind: 'bars', labels: ['its own language', 'the other language'], from: [0.8, 0.8], to: [0.3, 0.63], note: 'pieces for each word' }, see: 'Scores: compare the two languages.' },
  ],
  notes: [
    { question: 'How many joins are worth it?', text: ['Pieces for each word in two English sentences it had not seen:'],
      bar: 'pieces for each word, out of 6', rows: [['No joins, only letters', '4.77 pieces, 26 on the list', 0.795, false], ['20 joins', '3.23 pieces, 46 on the list', 0.538, false], ['50 joins', '2.59 pieces, 76 on the list', 0.432, false], ['100 joins', '1.77 pieces, 126 on the list', 0.295, true]],
      decision: '100. After 120 joins no pair in this short text turns up twice, so there is nothing left to join. With a large text it goes on for tens of thousands.', tryIt: [['Only 20 joins', { pieces: 20 }]] },
    { question: 'What does another language cost?', text: ['After 100 joins on English, an English word takes 1.77 pieces and a Spanish one 3.80. Learned from Spanish it is the other way round: 2.05 for Spanish and 3.86 for English.'],
      decision: 'Neither language is harder. The pieces simply fit what they were made from. Whoever chooses the texts decides who pays.', tryIt: [['Learn from Spanish', { text: 'spanish' }]] },
    { question: 'Where is the learning?', text: ['There is no network and no error here, only counting and joining. It is done once, before the model itself is trained, and then never changed.'],
      decision: 'Not everything in a chatbot is a neural network. Simple steps like this one decide what the network gets to see.' },
  ],
  quiz: [
    q('What does a chatbot read?', 'What is a token?', 'A piece of text with a number of its own', 'Often a word, sometimes part of a word, or a full stop.', ['Always exactly one word', 'Rare words are cut into several.'], ['Always exactly one letter, with the number of its place', 'Common words are one token.'], ['A whole sentence', 'A sentence is cut into many tokens.']),
    q('Why not whole words?', 'What happens to a word that the model has never met?', 'It is built from smaller pieces', 'In the worst case from single letters, so nothing is unreadable.', ['It is left out', 'Then names and new words would vanish from the text.'], ['The model stops with an error', 'Pieces make sure that this never happens.'], ['It is replaced by a known word', 'Nothing is swapped. It is spelled from smaller pieces.']),
    q('Join the most common pair', 'The pairs in a text are "t h" 40 times, "e r" 31 times and "z q" once. Which is joined first?', '"t h"', 'The most common pair always comes first.', ['"z q"', 'A pair that turns up once saves almost nothing.'], ['"e r"', 'It is common, but it has to wait. After each join the pairs are counted again.'], ['All three at the same time', 'One pair is joined at a time: the most frequent.']),
    q('Blind to letters', 'A chatbot miscounts the letters in "strawberry". Why is that no surprise?', 'It sees numbers for pieces, not letters', 'The letters are hidden inside the pieces.', ['It has not learned to count to ten', 'It could count things it can see.'], ['The word is too long', 'It has trouble with short words too.'], ['It was never shown the word', 'It knows the word. But it sees it as a few pieces.']),
    q('Some languages cost more', 'The same message takes 20 tokens in one language and 50 in another. Why?', 'The pieces were learned mostly from texts in the first language', 'Its words became whole pieces, while the others stay in crumbs.', ['The second language is harder to learn for people', 'What is hard for people plays no part. What counts is which texts the pieces were made from.'], ['The second language says more', 'It is the same message.'], ['The second message was typed more slowly, and typing time is counted in tokens', 'Typing speed changes nothing. The pieces fit the first language better.']),
    (r) => { const w = between(r, 3, 8) * 100; return q('Why not single letters?', `A text has ${w} words. In this lesson a word took 1.8 pieces, or 4.8 letters. About how much shorter is the text in pieces?`, 'Less than half as long', `${Math.round(w * 1.8)} pieces against ${Math.round(w * 4.8)} letters.`, ['Exactly as long', 'Joining letters makes fewer pieces.'], ['Ten times shorter', `That would be ${Math.round(w * 0.48)} pieces, fewer than there are words.`], ['Twice as long', 'Pieces are longer than letters, so there are fewer of them.']); },
    q('Join the most common pair', 'What does this method learn from?', 'Only from counting pairs in a text', 'It needs no labels, no network and no error.', ['From a list of correct words', 'It has no such list, and needs none.'], ['From the answers of the chatbot', 'The pieces are fixed before the chatbot is trained.'], ['From the meaning of the words', 'It knows no meanings. It counts which pairs are frequent.']),
  ],
};
