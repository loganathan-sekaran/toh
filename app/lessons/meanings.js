const { KINDS, Meanings } = require('../core/meanings');
const { pick, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'meanings', name: 'Word meanings', level: 3, kind: 'Embeddings', test: true, freshData: true,
  about: 'Turn words into places on a map. Watch "cat" and "dog" move together, though nobody says what they mean.',
  steps: 600, stepName: 'correction', speed: 3, markEvery: 20,
  create: (settings, seed) => new Meanings(settings, seed),
  defaults: { size: 2, reach: 3, sentences: 400, rate: 0.03 },
  settings: [
    { key: 'sentences', name: 'Sentences to read', short: 'Sentences', values: [20, 50, 100, 400], help: 'A word is only as clear as the company it has been seen in.' },
    { key: 'reach', name: 'How many words away counts as near', short: 'Near means within', values: [1, 2, 3, 4], help: 'With 1, only direct neighbours count. Those are often "the" or "a", which stand beside everything.' },
    { key: 'size', name: 'Numbers for each word', short: 'Numbers', values: [1, 2, 3, 8], help: 'Two can be drawn as a map. Real language models use hundreds or thousands.' },
    { key: 'rate', name: 'Learning rate', values: [0.003, 0.01, 0.03, 0.1], help: 'How far each correction moves the words.' },
  ],
  measures: [
    { key: 'friends', name: 'Closest words of the same kind', main: true, better: 'high', format: percent, share: (v) => v, about: 'For each of 16 words, how many of its 3 closest words are of the same kind: an animal beside animals, a vehicle beside vehicles. By chance it would be 20%.' },
    { key: 'gap', name: 'How clearly the kinds stand apart', better: 'high', format: (v) => v.toFixed(2), share: (v) => Math.min(1, v), about: 'How much more alike two words of the same kind are than two of different kinds. 0 means no difference.' },
  ],
  status(sim) {
    const words = sim.sentence, near = words.filter((_, i) => i !== sim.centre && Math.abs(i - sim.centre) <= sim.settings.reach);
    if (!sim.steps) return 'Every word starts at a random place near the middle. They mean nothing yet.';
    return `Reading "${words.join(' ')}". The word "${words[sim.centre]}" moves so that it fits better with: ${near.join(', ')}.`;
  },
  watch: 'Each label is a word, placed by its two numbers. The colours show the kind of word, but only to you. The model never sees them. It just reads sentences and asks, over and over: which words turn up near this one? Words that keep the same company end up in the same direction from the middle.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (now.friends > 0.9) return { name: 'Kinds found', good: true, text: 'Animals stand with animals and food with food. It worked that out only from which words appear together.' };
    if (s.size === 1) return { name: 'No room', good: false, text: 'With one number, words can only stand on a line, to the left or to the right. That is not enough to keep four kinds apart.' };
    if (s.sentences <= 50) return { name: 'Read too little', good: false, text: 'Some words turned up only once or twice, so their company was mostly chance. Give it more sentences.' };
    return { name: 'Sorting itself out', good: true, text: sim.steps < 500 ? 'Some kinds are together, others still overlap. Train for longer.' : 'Two kinds may have ended up in the same direction. With only two numbers there is little room, and it depends on luck. Try new luck, or 3 numbers.' };
  },
  ideas: [
    { term: 'Words are not numbers', say: 'A network can only calculate with numbers. You could number the words in a dictionary, but then cat might be five hundred and catalogue five hundred and one. Those numbers say nothing about meaning.', picture: { kind: 'flow', boxes: ['cat', '500', 'catalogue', '501'], note: 'close in number, far in meaning' }, see: 'Watch: here each word gets two numbers that do mean something.' },
    { term: 'A word and its company', say: 'You can tell a word by the company it keeps. The something sleeps on straw. Feed the something some hay. You have a good idea what something is, though nobody told you.', picture: { kind: 'words', words: ['feed', 'the', '?', 'some', 'hay'], weights: [0.8, 0.1, 0, 0.2, 0.9], note: 'the neighbours give it away' }, see: 'Watch: the sentence it is reading is under the map.' },
    { term: 'A place for every word', say: 'Give each word a place on a map. When a word turns up near certain others, move it a little towards the places that fit those others. After many sentences, words with the same company stand together.', picture: { kind: 'dots', movers: [[[-0.1, 0.1], [-0.6, 0.55], 1], [[0.2, -0.1], [-0.4, 0.65], 1], [[0, 0.2], [0.6, -0.4], 0], [[-0.2, -0.1], [0.45, -0.6], 0]], note: 'words of a kind drift together' }, see: 'Watch: train slowly and follow one word.' },
    { term: 'Embeddings', say: 'The list of numbers that stands for a word is called its embedding. Words with similar meanings get similar numbers. Dog might be eight and two, cat seven and three, and bus one and nine. So a program can now work out that dog is closer to cat than to bus.', picture: { kind: 'bars', labels: ['dog and cat', 'dog and bus'], from: [0.5, 0.5], to: [0.95, 0.15], note: 'how alike the numbers are' }, see: 'Test: tap a word to see its closest neighbours.' },
    { term: 'Direction matters', say: 'To compare two words, look at the direction in which they lie from the middle. Same direction means alike. Opposite directions mean very different. How far out a word lies matters less. Four and one lies in the same direction as eight and two, only half as far out.', picture: { kind: 'dots', dots: [[0, 0, 6]], movers: [[[0, 0], [0.5, 0.5], 1], [[0, 0], [0.75, 0.6], 1], [[0, 0], [-0.6, -0.5], 0]], note: 'two point the same way, one the opposite way' }, see: 'Watch: kinds spread out like slices of a cake.' },
    { term: 'It learns our habits too', say: 'It learns from what people write, and that includes their prejudices. If texts always say he for doctors and she for nurses, the numbers will say so too. People have to check for that.', picture: { kind: 'flow', boxes: ['our texts', 'numbers', 'answers'], note: 'what goes in comes out again' }, see: 'Something to remember for every language model.' },
  ],
  notes: [
    { question: 'How far should "near" reach?', text: ['Measured as the share of each word\'s three closest words that are of the same kind. Middle of 10 runs of 600 corrections:'],
      bar: 'closest words of the same kind', rows: [['1 word away', '71%', 0.71, false], ['2 words away', '83%', 0.83, false], ['3 words away', '100%', 1, true], ['4 words away', '100%, but 63% in the worst run', 1, false]],
      decision: '3. The direct neighbours are often "the" and "a", which stand beside every kind of word. The telling words, such as "straw" or "wheels", stand further away.', tryIt: [['Try 1 word', { reach: 1 }]] },
    { question: 'How much must it read?', text: ['Middle of 10 runs of 600 corrections each. The number of corrections is the same, only the number of different sentences changes:'],
      bar: 'closest words of the same kind', rows: [['20 sentences', '38%', 0.38, false], ['50 sentences', '77%', 0.77, false], ['100 sentences', '85%', 0.85, false], ['400 sentences', '100%', 1, true]],
      decision: '400. Reading the same few sentences again and again does not replace reading more of them.', tryIt: [['Try 20 sentences', { sentences: 20 }]] },
    { question: 'How many numbers for each word?', text: ['More numbers give the words more room to spread out. Middle of 10 runs, and the worst run:'],
      bar: 'closest words of the same kind', rows: [['1 number', '46%, worst 44%', 0.46, false], ['2 numbers', '100%, worst 77%', 1, true], ['3 numbers', '100%, worst 88%', 1, false], ['8 numbers', '100%, worst 100%', 1, false]],
      decision: '2, so that you can see the map. If only the result counted it would be 8, because then the kinds never get in each other\'s way.', tryIt: [['Try 1 number', { size: 1 }], ['Try 8 numbers', { size: 8 }]] },
  ],
  quiz: [
    q('Words are not numbers', 'Why not simply use the position of a word in the dictionary as its number?', 'Close positions do not mean close meanings', 'Neighbours in the dictionary share letters, not sense.', ['A dictionary has too few words', 'It has plenty. The numbers just say nothing about meaning.'], ['Networks cannot read big numbers', 'They could. The trouble is what the numbers would stand for.'], ['Dictionaries are in the wrong language', 'Language is not the trouble. Position says nothing about meaning.']),
    q('A word and its company', '"Pour me a glass of cold zumo." You have never seen the last word. What can you tell?', 'It is probably something to drink', 'Pour, glass and cold keep company with drinks.', ['Nothing at all', 'The words around it say a lot.'], ['It is probably an animal', 'You do not pour animals into a glass.'], ['It is probably a place', 'One pours a drink into a glass, not a place.']),
    q('Embeddings', 'What is an embedding?', 'A list of numbers that stands for a word', 'Words with similar meanings get similar lists.', ['A short explanation in words', 'It holds numbers, not words.'], ['The number of times a word is used', 'That would be a single count, and says little about meaning.'], ['A picture of the word', 'It is a list of numbers, not a picture.']),
    (r) => { const kinds = Object.entries(KINDS), a = pick(r, kinds), b = pick(r, kinds.filter((k) => k !== a)), [x, y] = a[1].words, z = b[1].words[0]; return q('Direction matters', `After training, which word should lie in nearly the same direction as "${x}"?`, y, `Both are ${a[0] === 'food' ? 'things to eat' : a[0]}, so they keep the same company.`, [z, `It belongs to another kind (${b[0]}) and turns up beside other words.`], ['the', 'It stands beside words of every kind, so it belongs to none.'], ['none of them', 'One of them shares its sentences, and so its direction.']); },
    q('A place for every word', 'Who tells the model which words are animals?', 'Nobody. They only turn up in similar sentences', 'The colours on the map are for you.', ['The colours on the map', 'The model never sees them.'], ['A dictionary', 'It only reads the sentences.'], ['The first letter of each word, which is the same for words of one kind', 'Letters say nothing about meaning. The company of a word does.']),
    q('It learns our habits too', 'A company trains word numbers on old job adverts. What should it watch for?', 'That old prejudices about people end up in the numbers', 'The model copies the habits of its texts, good and bad.', ['That the numbers will be too neutral to tell one job from another', 'Texts are written by people, and are seldom neutral.'], ['Nothing, since numbers are fair', 'Numbers learned from unfair texts are unfair too.'], ['That the adverts are too short', 'Length is no danger. Old prejudice in them is.']),
    q('A place for every word', 'A word appeared only once in all the sentences. How good is its place on the map?', 'Not reliable, because one sentence may be a coincidence', 'It takes many sentences to see what company a word keeps.', ['As good as any other', 'A word seen hundreds of times has had many more corrections.'], ['Perfect, since no second sentence can contradict the first one', 'No contradiction only means there was little to learn from.'], ['Wrong for certain', 'It may be right by luck. It is just not reliable.']),
  ],
};
