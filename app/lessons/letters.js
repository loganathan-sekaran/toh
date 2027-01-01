const { Letters, MODELS, WORDS } = require('../core/letters');
const { between, pick, plain, q } = require('../quiz-tools');

const about = (v) => v.toFixed(1);
module.exports = {
  key: 'letters', name: 'Next letter', level: 3, kind: 'Recurrent network', test: true,
  about: 'Read a word letter by letter, guess what comes next, and make up words nobody has used.',
  steps: 300, stepName: 'correction', speed: 2, markEvery: 10,
  create: (settings, seed) => new Letters(settings, seed),
  defaults: { words: 'places', model: 'rnn', memory: 24, rate: 0.01 },
  settings: [
    { key: 'words', name: 'Words to learn from', short: 'Words', options: WORDS },
    { key: 'model', name: 'Choose the model', short: 'Model', options: MODELS },
    { key: 'memory', name: 'Memory', values: [4, 8, 16, 24, 32], help: 'Recurrent network only. How many numbers it carries from letter to letter.' },
    { key: 'rate', name: 'Learning rate', values: [0.001, 0.003, 0.01, 0.03], help: 'Recurrent network only. How far each correction moves the weights.' },
  ],
  measures: [
    { key: 'unseen', name: 'Letters it hesitates between, new words', main: true, better: 'low', format: about, share: (v) => Math.min(1, v / 27), about: 'How many letters it is torn between at each step, on average, in words it never saw. With 27 signs to choose from, pure guessing gives 27. Being certain and right gives 1. The usual name for this score is perplexity.' },
    { key: 'training', name: 'The same, on its training words', better: 'low', format: about, share: (v) => Math.min(1, v / 27), about: 'If this is far lower than the one above, it is learning its words by heart.' },
  ],
  status(sim, s) {
    const made = [0, 1, 2].map((k) => sim.invent((() => { let a = 0.37 + 0.21 * k + sim.steps * 0.0137; return () => { a = (a * 9.13 + 0.417) % 1; return a; }; })())).join(', ');
    if (!sim.steps) return `Untrained. Asked to make up words, it stutters: ${made}.`;
    return `Words it makes up now: ${made}. ${s.model === 'rnn' ? '' : 'It only counts letters, so it learned everything at once.'}`;
  },
  watch: 'The picture shows one training word, read from left to right. Under each letter are the three letters it expects next, with the real next letter in green. At first it expects anything. Later it knows that "ford" often ends a name, and that "q" never comes.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (now.unseen > now.training * 1.8) return { name: 'Overfitting', good: false, text: `It knows its own words far better than new ones. ${s.words === 'animals' ? 'Animal names follow few common rules, and there are only about a hundred here. There is little to learn except the names themselves.' : 'It has too few examples to go by.'}` };
    if (now.unseen > 5) return { name: 'Still unsure', good: false, text: s.model === 'rnn' ? 'Train for longer, or give it more memory.' : 'With so short a memory it cannot do much better, because it forgets how the word began.' };
    return { name: 'Found the pattern', good: true, text: 'New words surprise it hardly more than its own. It has learned how such names are built, not only the names.' };
  },
  ideas: [
    { term: 'What comes next?', say: 'Cover the end of a word. After t, i, g, e, you expect an r. You learned that by reading. A machine can learn it in the same way, by guessing the next letter again and again.', picture: { kind: 'words', words: ['t', 'i', 'g', 'e', '?'], weights: [0.2, 0.3, 0.5, 0.7, 1], note: 'guess the letter that is hidden' }, see: 'Watch: the guesses stand below each letter.' },
    { term: 'Text is its own teacher', say: 'Nobody has to write down the right answers. The next letter is already there in the word. Every bit of text ever written can be used for practice. The big language models are trained in this way too.', picture: { kind: 'flow', boxes: ['read', 'guess', 'uncover', 'correct'], note: 'the text holds the answer' }, see: 'Watch: the real next letter is green.' },
    { term: 'A memory that is carried along', say: 'To guess well, you must remember what came before. A recurrent network reads one letter, updates a small memory, and passes it on to the next letter. The same weights are used at every step.', picture: { kind: 'flow', boxes: ['a', 'memory', 's', 'memory', 'h'], note: 'letter, memory, letter, memory' }, see: 'Design: change how much memory it has.' },
    { term: 'Why counting is not enough', say: 'You could simply count which letter follows which. But after an e almost anything can follow. Only with the whole beginning of the word in mind does the next letter become clear.', picture: { kind: 'bars', labels: ['last letter only', 'last two letters', 'the whole word'], from: [1, 1, 1], to: [0.23, 0.14, 0.085], note: 'letters it hesitates between' }, see: 'Design: compare the three models.' },
    { term: 'Making things up', say: 'Let it guess the first letter, take that guess as given, and let it guess the next one. Go on until it guesses the end. The result is a new word, such as tiraffe, that sounds right but may never have existed.', picture: { kind: 'flow', boxes: ['guess', 'add it', 'guess', 'add it', 'stop'], note: 'its own guess becomes the input' }, see: 'Test: let it invent words.' },
    { term: 'Learning the rule or the list', say: 'With words that share a pattern, it learns the pattern. With a short list of unrelated names, there is no pattern to find, and it learns the list by heart, which is overfitting. The data decides what can be learned.', picture: { kind: 'bars', labels: ['villages, new words', 'animals, new words'], from: [0, 0], to: [0.085, 0.65], note: 'letters it hesitates between' }, see: 'Design: switch from villages to animals.' },
  ],
  notes: [
    { question: 'How much of the word must it remember?', text: ['The simplest language model counts which letter follows which. It takes no training, so any network has to beat it. Letters it hesitates between in villages it never saw, middle of 6 runs of 300 corrections:'],
      bar: 'out of 27, shorter is better', rows: [['Last letter only', '6.2', 0.23, false], ['Last two letters', '3.8', 0.14, false], ['Recurrent network', '2.3', 0.085, true]],
      decision: 'The recurrent network. Knowing how the word began is worth the trouble of training.', tryIt: [['Last letter only', { model: 'pairs' }], ['Last two letters', { model: 'triples' }]] },
    { question: 'How big should the memory be?', text: ['Same measure, middle of 6 runs of 300 corrections:'],
      bar: 'out of 27, shorter is better', rows: [['4 numbers', '7.1, worse than counting letters', 0.263, false], ['8 numbers', '4.1', 0.151, false], ['16 numbers', '2.4', 0.09, false], ['24 numbers', '2.3', 0.085, true], ['32 numbers', '2.2', 0.083, false]],
      decision: '24. Beyond 16 there is almost nothing to gain, and every number costs time.', tryIt: [['Try 4 numbers', { memory: 4 }]] },
    { question: 'Does it invent, or repeat what it read?', text: ['A trained model was asked for 200 words, three times over. About half were villages from its own list. One to four in a hundred were real villages it had never been shown, kept back for the test. The rest, nearly half, were new combinations or slips.'],
      decision: 'Both. That is worth remembering with any text machine: part of what sounds new is repeated, and nothing in the text tells you which part.' },
    { question: 'What if the words have no pattern?', text: ['The animal names share few building blocks. After 300 corrections the network hesitates between 5.5 letters on its own animals, and 17.7 on new ones. Counting the last letter does no worse, with 16.0. More training makes new animals more surprising, not less.'],
      decision: 'The villages are the default, because they have a rule to find. The animals are there to show what happens when there is none.', tryIt: [['Try the animals', { words: 'animals' }]] },
  ],
  quiz: [
    q('Text is its own teacher', 'Who gives the right answers when a model learns to guess the next letter?', 'The text itself, because the next letter is already there', 'That is why any text can be used for practice.', ['A person who labels each letter', 'No labels are needed. The answer is the next letter.'], ['Nobody, so it cannot be corrected', 'It is corrected at every single letter.'], ['A second network that already knows all the words and corrects the first', 'No second network is needed. The text holds its own answers.']),
    q('A memory that is carried along', 'How does a recurrent network remember the start of a word?', 'It passes a small memory from letter to letter', 'Each letter updates it, and the guess is made from it.', ['It reads all letters at the same moment', 'That is closer to how attention works. This one goes letter by letter.'], ['It keeps a separate network for each position', 'The same weights are used at every step.'], ['It writes the word down in a file', 'Nothing is written down. A memory is passed along.']),
    q('Why counting is not enough', 'A model knows only the last letter, an "o". Why is it unsure what comes next?', 'Very different words have an "o", and it cannot tell which one it is in', 'The beginning of the word would tell it, but it has no memory of that.', ['The letter "o" is rare', 'Even a common letter leaves many ways to go on.'], ['It has not been trained for long enough to know what follows an "o" in every word', 'Counting is finished after one pass. More of it changes nothing.'], ['The model cannot read vowels', 'It reads all letters. One letter alone is just too little.']),
    q('Making things up', 'How does the model produce a whole new word?', 'It guesses a letter, adds it, and guesses again', 'Its own output becomes its next input, until it guesses the end.', ['It picks a word from its list', 'It has no list. It can only give chances for the next letter.'], ['It guesses all letters at once', 'It works through the word from left to right.'], ['It copies a word from its training text', 'It builds the word letter by letter, so new ones come out.']),
    (r) => { const a = between(r, 2, 4), b = between(r, 12, 18); return q('Learning the rule or the list', `On its own words a model hesitates between ${a} letters, on new words between ${b}. What has it done?`, 'Learned its words by heart', 'New words surprise it far more. It has not found a rule that carries over.', ['Found a good rule', 'Then new words would surprise it hardly more than its own.'], ['Learned nothing', `Then its own words would surprise it as much. ${a} is far better than guessing among 27.`], ['Trained too little', 'Then it would hesitate on its own words too.']); },
    plain('maths', (r) => { const n = pick(r, [4, 5, 20]); return q('What comes next?', `A model is torn between ${n} equally likely letters. What chance does it give each of them?`, `${100 / n}%`, `The chances add up to 100%, so ${n} equal ones get ${100 / n}% each.`, [`${n}%`, 'That is the number of letters, not a share of 100%.'], [`${100 - 100 / n}%`, 'That is what is left over for the others.'], ['50%', 'That would be two letters. Here there are more to share the chance.']); }),
    q('Learning the rule or the list', 'You want a model that invents good village names. What helps most?', 'Many real village names to learn from', 'The more examples share a pattern, the more there is to find.', ['One very long village name, shown to it many times', 'One example shows no pattern.'], ['A list of animals', 'It would learn how animals are spelled.'], ['A larger learning rate', 'The rate does not teach it what names look like. Examples do.']),
  ],
};
