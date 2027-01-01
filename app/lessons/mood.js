const { MODELS, Mood } = require('../core/mood');
const { between, pick, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'mood', name: 'Happy or sad?', level: 3, kind: 'Sorting sentences', test: true, freshData: true,
  about: 'Weigh the words of a sentence to tell its mood. Then meet the word that ruins everything: "not".',
  steps: 300, stepName: 'correction', speed: 2, markEvery: 5,
  create: (settings, seed) => new Mood(settings, seed),
  defaults: { model: 'words', tricky: 'some', rate: 1 },
  settings: [
    { key: 'model', name: 'Choose the model', short: 'Looks at', options: MODELS },
    { key: 'tricky', name: 'Training sentences with "not"', short: 'With "not"', values: ['none', 'some', 'many'], help: 'None, one in five, or half of the 200 training sentences.' },
    { key: 'rate', name: 'Learning rate', values: [0.01, 0.03, 0.1, 0.3, 1, 3], help: 'How far each correction moves the weights.' },
  ],
  measures: [
    { key: 'unseen', name: 'Accuracy on new sentences', main: true, better: 'high', format: percent, share: (v) => v, about: 'The share it gets right of 80 sentences it has not seen, of the same mix as its training sentences. Guessing would score about 50%.' },
    { key: 'tricky', name: 'Accuracy on sentences with "not"', better: 'high', format: percent, share: (v) => v, about: '60 sentences such as "the film was not good", never used for training. Well below 50% means it falls for them: it reads "good" and ignores the "not".' },
    { key: 'training', name: 'Accuracy on its training sentences', better: 'high', format: percent, share: (v) => v, about: 'If even this stays low, the model is too simple for what it is asked.' },
  ],
  status(sim) {
    const s = sim.unseen[sim.shown % sim.unseen.length], { p } = sim.read(s.text), says = p > 0.5 ? 'happy' : 'sad', truth = s.label ? 'happy' : 'sad';
    if (!sim.steps) return 'No word has a weight yet, so every sentence is a coin toss.';
    return `It takes this for ${says} (${percent(p > 0.5 ? p : 1 - p)} sure). ${says === truth ? 'Right.' : `Wrong, it is ${truth}.`} Orange words pull towards happy, blue words towards sad.`;
  },
  watch: 'A new sentence is weighed word by word. The stronger the colour, the heavier the word. All weights are added up, and the total decides. Nobody gave it a list of happy words. It found the weights from 200 sentences marked happy or sad.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (s.model === 'words' && now.tricky < 0.6 && s.tricky !== 'none') return { name: 'Underfitting: too simple', good: false, text: 'It adds up single words, so "not" can only have one weight of its own. But "not" turns good into bad and bad into good. No single weight does both. Let it look at pairs.' };
    if (now.tricky < 0.2) return { name: 'Never saw a "not"', good: false, text: 'It is perfect on sentences like its own, and fails on every one with "not". It cannot know what it was never shown. Put such sentences into the training.' };
    if (now.unseen < 0.8) return { name: 'Not learned yet', good: false, text: 'Train for longer, or raise the learning rate.' };
    if (now.tricky < 0.85) return { name: 'Halfway there', good: true, text: 'It has met some pairs, such as "not good", but not all of them. Every pair has to be seen at least once. More examples with "not" will help.' };
    return { name: 'Healthy', good: true, text: 'It handles plain sentences and those with "not". It still knows only the words and pairs it has met.' };
  },
  ideas: [
    { term: 'What a sentence feels like', say: 'Shops want to know if a review is friendly or angry. Nobody can read a million of them. A program that sorts texts by mood does what is called sentiment analysis.', picture: { kind: 'flow', boxes: ['review', 'model', 'happy or sad'], note: 'from text to a mood' }, see: 'Watch: each sentence is judged happy or sad.' },
    { term: 'A bag of words', say: 'The simplest way is to forget the order. Shake all the words of a sentence in a bag, and look only at which ones are there. That is crude, and works surprisingly often.', picture: { kind: 'words', words: ['was', 'film', 'great', 'the'], weights: [0, 0.1, 1, 0], note: 'the order is lost' }, see: 'Watch: every word is weighed on its own.' },
    { term: 'A weight for every word', say: 'Each word gets a weight, say plus three for great, minus two for slow, and zero for words like the. Add them all up. Great food but slow comes to plus one, so it is a little happy. The model finds these weights by itself, from sentences marked happy or sad.', picture: { kind: 'bars', labels: ['great', 'the', 'awful'], from: [0.5, 0.5, 0.5], to: [0.95, 0.5, 0.05], note: 'towards sad, or towards happy' }, see: 'Watch: scroll down to the list of weights.' },
    { term: 'The trouble with not', say: 'The film was not good. A bag of words sees good, and smiles. The little word not has to turn the meaning round, but a weight can only add or take away. It cannot turn other words around.', picture: { kind: 'words', words: ['the', 'film', 'was', 'not', 'good'], weights: [0, 0, 0, 1, 0.6], note: 'one little word changes everything' }, see: 'Scores: accuracy on sentences with not.' },
    { term: 'Looking at pairs', say: 'Let it also weigh two words together. Now not good can have a weight of its own, say minus three, while good alone has plus two. But it must have met that very pair before, and there are very many pairs.', picture: { kind: 'words', words: ['the film', 'film was', 'was not', 'not good'], weights: [0, 0, 0.2, 1], note: 'two words, one weight' }, see: 'Design: choose words and pairs.' },
    { term: 'It knows only what it was shown', say: 'Train it without a single not, and it scores full marks on sentences of that sort. Then show it one with not, and it fails. A perfect score only holds for things like those in the test.', picture: { kind: 'bars', labels: ['sentences like its own', 'sentences with not'], from: [0.5, 0.5], to: [1, 0.02], note: 'perfect, and hopeless' }, see: 'Design: set training sentences with not to none.' },
  ],
  notes: [
    { question: 'Are single words enough?', text: ['Without any "not", yes: every new sentence is right. With "not" in the training sentences, single words cannot cope, however long they train. Accuracy on new sentences, middle of 10 runs of 300 corrections:'],
      bar: 'accuracy on new sentences', rows: [['Words, no "not" in training', '100%', 1, false], ['Words, "not" in one in five', '76%', 0.76, false], ['Words, "not" in half', '45%, no better than a coin', 0.45, false], ['Pairs, "not" in one in five', '89%', 0.89, false], ['Pairs, "not" in half', '95%', 0.95, false]],
      decision: 'The lesson starts with single words, so that you run into the wall first. Then let it look at pairs.', tryIt: [['Pairs', { model: 'pairs' }], ['Pairs, many "not"', { model: 'pairs', tricky: 'many' }]] },
    { question: 'Is a perfect score a good sign?', text: ['Trained without "not", both models score 100% on new sentences of the same sort. On the 60 sentences with "not" they score 0%. They are not guessing there: they are wrong every time, because "good" makes them sure.'],
      bar: 'accuracy on sentences with "not"', rows: [['Pairs, none in training', '0%', 0, false], ['Pairs, in one in five', '55%', 0.55, false], ['Pairs, in half', '100%', 1, false]],
      decision: 'Test on the kind of thing you will meet later, and not only on more of the same.', tryIt: [['Pairs, no "not"', { model: 'pairs', tricky: 'none' }]] },
    { question: 'Which learning rate?', text: ['Words and pairs with some "not", accuracy on new sentences, middle of 10 runs of 300 corrections:'],
      bar: 'accuracy on new sentences', rows: [['0.01', '61%', 0.61, false], ['0.1', '82%', 0.82, false], ['0.3', '85%', 0.85, false], ['1', '89%', 0.89, true], ['3', '95%', 0.95, false]],
      decision: '1. A larger rate does even better here, because most weights are seldom touched. 1 is slow enough to follow.', tryIt: [['Try 0.01', { rate: 0.01 }]] },
  ],
  quiz: [
    q('A bag of words', '"The dog bit the man" and "the man bit the dog". What does a bag of words make of them?', 'They are exactly the same to it', 'Both hold the same words, and the order is lost.', ['It sees who bit whom', 'That needs the order of the words.'], ['It rejects the second one', 'It has no idea what is likely. It only adds up weights.'], ['It finds the second one sadder', 'Both have the same words, so they score the same.']),
    q('A weight for every word', 'After training, which weight would you expect for the word "the"?', 'Close to zero', 'It turns up equally in happy and sad sentences, so it says nothing.', ['Strongly happy', 'Then every sentence with "the" would lean towards happy.'], ['Strongly sad', 'Then every sentence with "the" would lean towards sad.'], ['A different one in every sentence', 'A word has one weight. For "the" it ends near zero.']),
    q('The trouble with not', 'Why can no single weight for "not" be right?', 'It must turn good words bad and bad words good', 'A weight only ever pushes one way.', ['The word is too short', 'Length does not matter to the model.'], ['The word is too rare', 'Even in half of all sentences it does not work.'], ['It appears only at the start of a sentence, far from the other words', 'Its place is not the reason. It turns the meaning around.']),
    q('Looking at pairs', 'A model that weighs pairs has never met "not dull". What does it do with it?', 'It has no weight for that pair, and falls back on the single words', 'So it may well get it wrong.', ['It works out what the pair means from "not good", which it has met many times', 'It has no such reasoning. Each pair stands alone.'], ['It refuses to answer', 'It always gives an answer, right or wrong.'], ['It counts "not" twice', 'It counts each word once. The pair itself is unknown to it.']),
    q('It knows only what it was shown', 'A model scores 100% on test sentences. Users complain anyway. What is the likely reason?', 'Users write things that the test did not contain', 'A score says something only about things like those in the test.', ['A score of 100% is too high to be possible', 'It is possible on a simple test, as this lesson shows.'], ['The users are wrong', 'Look at what they write before you decide that.'], ['The model became worse after the test', 'It does not change after training. The test was too narrow.']),
    (r) => { const a = between(r, 2, 4), b = between(r, 1, 3), n = pick(r, [-1, -2]); const sum = a - b + n; return q('A weight for every word', `The weights are: lovely ${a}, noisy ${-b}, small ${n}. What is the total for "small noisy lovely"?`, String(sum), `${a} minus ${b} minus ${-n} makes ${sum}.`, [String(a + b - n), 'That treats all weights as if they pulled towards happy.'], [String(a + b - n + 10), 'Add up the three weights again, minding the signs.'], ['It has no total', 'It has. Add the three weights.']); },
    q('A weight for every word', 'The model knows "great" as a happy word, and it has never met the word "late". What will it say about "Great, my train is late again"?', 'Happy, because of "great"', 'It has no sense of irony. It sees a happy word.', ['Sad, because it understands irony', 'It only adds up weights of words.'], ['It says that the writer is joking', 'It can only answer happy or sad.'], ['Sad, because of "late"', 'It has never met this word, so it has no weight for it.']),
  ],
};
