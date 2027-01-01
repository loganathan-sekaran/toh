const { NextWord } = require('../core/nextword');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'nextword', name: 'The next word', level: 6, kind: 'A tiny language model', test: true,
  about: 'Train a language model on 34 sentences. Turn up the heat, and catch it making things up.',
  steps: 300, stepName: 'correction', speed: 2, markEvery: 15,
  create: (settings, seed) => new NextWord(settings, seed),
  defaults: { context: 3, units: 24, rate: 0.01 },
  settings: [
    { key: 'context', name: 'Words it can look back', short: 'Looks back', values: [1, 2, 3, 5], help: 'Called the context. A large chatbot can look back over hundreds of thousands of pieces.' },
    { key: 'units', name: 'Hidden units', short: 'Units', values: [4, 8, 24, 48], help: 'Room to store what it has read. Too little, and the facts do not fit in.' },
    { key: 'rate', name: 'Learning rate', values: [0.003, 0.01, 0.03], help: 'How far each correction moves the weights.' },
  ],
  measures: [
    { key: 'facts', name: 'Capitals it knows', main: true, better: 'high', format: (v) => `${Math.round(v * 8)} of 8`, share: (v) => v, about: 'Asked for "the capital of france is" and seven others, how often its first choice is right. It read each of these facts in training, so this tests its memory.' },
    { key: 'choices', name: 'Words it hesitates between', better: 'low', format: (v) => v.toFixed(1), share: (v) => Math.min(1, v / 20), about: 'On average, at each place in its sentences. It cannot reach 1, because after "the" there really are many ways to go on.' },
    { key: 'invented', name: 'How sure it is about places that do not exist', better: 'low', format: percent, share: (v) => v, about: 'Its first choice for the capitals of Atlantis and Narnia. It never says that it does not know. It simply gives the likeliest next word.' },
  ],
  status(sim) {
    const e = sim.example, { word, share } = sim.best(e.start);
    return `Reads "${e.start.slice(-3).join(' ') || '(start)'}". Says "${word === '.' ? 'end' : word}" (${percent(share)} sure). The text says "${e.word === '.' ? 'end' : e.word}".`;
  },
  watch: 'It reads the start of a sentence and gives every word it knows a chance of coming next. The bars show the likeliest. Green is the word that really follows. That is all a language model ever does, small or large. Everything else grows out of it.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (s.context === 1) return { name: 'Too short a view', good: false, text: 'It sees only one word back. After "is" it cannot know which country was asked about. Let it look back further.' };
    if (now.facts < 0.99 && sim.steps < 250) return { name: 'Still reading', good: true, text: 'The common phrases come first and the single facts later. Train for longer.' };
    if (now.facts < 0.99) return { name: 'Not enough room', good: false, text: 'It knows how sentences sound, but not all the facts. More hidden units give it more room to store them.' };
    return { name: 'Fluent, and full of itself', good: true, text: `It knows all eight capitals. It would also name one for Atlantis. Nothing in it marks the difference between a fact and a good guess.` };
  },
  ideas: [
    { term: 'One word at a time', say: 'Once upon a. You can feel the next word coming. A language model does just this. It looks at the text so far and gives every word it knows a chance of coming next. Here time may get ninety percent, and hill only one.', picture: { kind: 'words', words: ['once', 'upon', 'a', '?'], weights: [0.3, 0.5, 0.7, 1], note: 'what comes next?' }, see: 'Watch: the bars are the chances.' },
    { term: 'Writing is guessing again and again', say: 'To write a sentence, it draws a word, adds it to the text, and guesses the next. It never plans the whole sentence. A chatbot answers you in the same way, one small piece after another.', picture: { kind: 'flow', boxes: ['text so far', 'chances', 'draw', 'add it'], note: 'round and round' }, see: 'Test: watch it write a sentence.' },
    { term: 'Facts come along by accident', say: 'Nobody teaches it geography. But to guess the word after the capital of France is, it has to store that it is Paris. Facts are a by product of guessing well.', picture: { kind: 'bars', labels: ['paris', 'rome', 'tokyo'], from: [0.05, 0.05, 0.05], to: [0.97, 0.01, 0.01], note: 'the capital of france is' }, see: 'Scores: capitals it knows.' },
    { term: 'How far back it can see', say: 'It only sees the last few words, here three to begin with. This is called its context window. What lies further back does not exist for it. When a long chat seems to forget how it began, this is often the reason.', picture: { kind: 'words', words: ['the', 'capital', 'of', 'france', 'is'], weights: [0, 0, 1, 1, 1], note: 'it can look back three words' }, see: 'Design: let it look back only one word.' },
    { term: 'Temperature', say: 'Should it always take the likeliest word? Then it always says the same. The temperature decides how much it dares. If cat has seventy percent and dog thirty, a low temperature takes cat nearly every time, and a high one takes dog almost as often. Low is safe and dull. High is lively, and sooner or later nonsense.', picture: { kind: 'bars', labels: ['likeliest word', 'second', 'third', 'fourth'], from: [0.95, 0.04, 0.01, 0.01], to: [0.4, 0.25, 0.2, 0.15], note: 'heat makes the chances more even' }, see: 'Test: move the temperature.' },
    { term: 'Why it makes things up', say: 'Ask for the capital of Atlantis. It never read about one. But it has to give some next word, and a city sounds right. A confident invention like this is called a hallucination.', picture: { kind: 'flow', boxes: ['no fact', 'still a next word', 'sounds right'], note: 'it cannot leave a gap' }, see: 'Test: ask about Atlantis.' },
    { term: 'From here to a chatbot', say: 'A chatbot has billions of weights and has read a large part of the internet. Afterwards it is trained with help from people, to be useful and polite. But underneath it still guesses the next piece.', picture: { kind: 'flow', boxes: ['read a lot', 'guess', 'learn manners', 'chatbot'], note: 'the same idea, very much larger' }, see: 'The next two lessons add notes and tools to it.' },
  ],
  notes: [
    { question: 'How far back must it look?', text: ['Eight capitals were in the training sentences. How many it knows after 300 corrections, middle of 10 runs:'],
      bar: 'capitals it knows', rows: [['1 word back', 'none', 0, false], ['2 words back', '8 of 8', 1, false], ['3 words back', '8 of 8', 1, true], ['5 words back', '8 of 8', 1, false]],
      decision: '3. With one word it sees only "is", and that says nothing about the country. Two are enough for this fact, three make its sentences smoother.', tryIt: [['Look back 1 word', { context: 1 }]] },
    { question: 'How much room do the facts need?', text: ['Capitals it knows after 300 corrections, middle of 10 runs:'],
      bar: 'capitals it knows', rows: [['4 units', 'none', 0, false], ['8 units', '5 of 8', 0.625, false], ['24 units', '8 of 8', 1, true], ['48 units', '8 of 8', 1, false]],
      decision: '24. With 8 units the sentences already sound right, while some facts are wrong. How it sounds tells you nothing about what it knows.', tryIt: [['Try 8 units', { units: 8 }]] },
    { question: 'What does the heat do?', text: ['The same trained model was asked four times to go on from "the".', 'At 0 it wrote the same sentence four times. At 1 it wrote sensible sentences such as "the capital of peru is lima". At 2 it wrote things like "the capital of peru is purrs".'],
      decision: 'About 0.5 to 1. For facts keep it low, for stories turn it up. The knowledge is the same at any heat. Only the daring changes.' },
    { question: 'Can more training stop it from inventing?', text: ['After 300 and after 600 corrections it knows all eight real capitals. In both cases its first choice for Atlantis is a real city, with a chance around 16%. That is less sure than for real countries, where it is around 80%.'],
      decision: 'No. More reading cannot supply a fact that does not exist. A low chance is a hint, but the sentence it writes does not show it. That is why the next lesson lets it look things up.' },
  ],
  quiz: [
    q('One word at a time', 'What does a language model give you, strictly speaking?', 'A chance for every possible next word', 'The text comes from drawing one, again and again.', ['A finished, planned answer', 'It has no plan. It goes word by word.'], ['The one true answer', 'It knows what is likely to be written, not what is true.'], ['A list of true facts', 'It gives chances for words. True and false are not marked.']),
    q('How far back it can see', 'In a very long chat, the bot forgets what you said at the start. What is a likely reason?', 'The start has dropped out of its context', 'What it cannot see does not exist for it.', ['It is bored', 'It has no moods.'], ['It has learned something new in the meantime', 'Its weights do not change while you chat.'], ['The chat was deleted', 'The chat is still there. The model can just not read that far back.']),
    q('Temperature', 'You want the same dependable answer every time. What do you do?', 'Set the temperature close to 0', 'Then it always takes the likeliest word.', ['Set the temperature very high', 'Then unlikely words get their turn, and the answers vary.'], ['Train it with more units', 'That changes what it knows, not how it draws.'], ['Ask the question twice', 'Each time it draws again. A low temperature makes the draw dependable.']),
    q('Why it makes things up', 'Why does it name a capital for Atlantis?', 'It must give some next word, and a city fits the sentence', 'It has no built-in way to say that it does not know.', ['It wants to trick you', 'It wants nothing. It continues text.'], ['It read about that capital somewhere in its training text and repeats it', 'It never did. That is the point.'], ['Atlantis has a capital', 'It does not exist. The model only continues the sentence.']),
    q('Facts come along by accident', 'Where in the network is it written that Paris is the capital of France?', 'Nowhere in one place. It is spread over many weights', 'That is why you cannot simply open it and correct a fact.', ['In a list of facts', 'There is no list, only weights.'], ['In the last word of the text that it was trained on, where it can look it up', 'The text is only what it reads at the moment.'], ['In one special unit', 'No single unit holds it. Many weights do, together.']),
    (r) => { const a = between(r, 50, 65), b = between(r, 20, 28); return q('Temperature', `The chances are "tea" ${a}%, "milk" ${b}%, and the rest for other words. What happens at temperature 0?`, 'It always says "tea"', 'At 0 only the likeliest word is left.', [`It says "tea" in ${a} of 100 cases`, 'That is what happens at temperature 1.'], ['It says all words equally often', 'That would be a very high temperature.'], ['It says nothing', 'It always says something. At 0 it takes the likeliest word.']); },
    q('Writing is guessing again and again', 'What happens right after it has written a word?', 'The word becomes part of the text it reads for the next guess', 'So an early slip can lead the whole sentence astray.', ['It checks whether the word was true, and takes it back if it was not', 'It has no way to check.'], ['It starts again from the beginning', 'It carries on from where it is.'], ['It forgets the words before it', 'It keeps them. The new word is added to them.']),
  ],
};
