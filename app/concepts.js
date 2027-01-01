// The ideas each lesson uses, introduced one at a time. Each has a short narration (spoken
// aloud and shown as the caption), a moving picture, and where to see it in the lesson.
//
// `picture` names one of the drawings in Concepts.js and gives it its settings:
//   flow   boxes in a row with a highlight travelling along them
//   bars   bars that move between two sets of values
//   grid   a small picture with a window or blocks moving over it
//   cards  a stack of remembered items, one of which is picked out
//   dots   dots on a square, with a line that swings or marks that travel
//   words  words that glow by how much they matter

const { TRAINED } = require('./lessons');
const { addIdeas } = require('./classes');

const HANOI = [
  {
    term: 'Reinforcement learning',
    say: 'Nobody shows the learner the answer. It tries moves, and the only feedback is a cost. From that alone, it has to work out what is good.',
    picture: { kind: 'flow', boxes: ['try', 'cost', 'try', 'cost', 'better'], note: 'learn by doing' },
    see: 'The whole lesson works this way.',
  },
  {
    term: 'The cost of a move',
    say: 'Every move costs one, until the puzzle is solved. So the cheapest way to play is the shortest way. Each extra disc doubles that shortest way and adds one: one disc takes one move, two take three, three take seven.',
    picture: { kind: 'flow', boxes: ['-1', '-1', '-1', '-1', 'done'], note: 'fewer moves, lower cost' },
    see: 'Watch, stage 2: the cost appears after each practice move.',
  },
  {
    term: 'The notebook (Q-learning)',
    say: 'For each position, it keeps a guess of how many moves each choice will take to finish. After every try, it rewrites one guess: one for this move, plus the best guess from where it landed. If the best guess there is two, the new guess is three.',
    picture: { kind: 'bars', labels: ['move A', 'move B', 'move C'], from: [0.2, 0.2, 0.2], to: [0.9, 0.35, 0.6], note: 'guesses get sharper with practice' },
    see: 'Watch, stage 2: "Learning from reward" shows the page being rewritten.',
  },
  {
    term: 'Exploring',
    say: 'If it only repeated what already works, it might never find something better. So now and then it makes a random move, just to see what happens.',
    picture: { kind: 'flow', boxes: ['best', 'best', 'random', 'best', 'random'], note: 'curiosity' },
    see: 'Design: the Curiosity slider.',
  },
  {
    term: 'A neural network and its weights',
    say: 'A network is a chain of simple steps. Each step is controlled by numbers called weights. A weight of two doubles what comes in, and a weight of one half halves it. Learning means adjusting those numbers until the answers come out right.',
    picture: { kind: 'flow', boxes: ['in', 'w', 'w', 'w', 'out'], note: 'the weights decide the answer' },
    see: 'Inside: "What it knows so far" draws every weight.',
  },
  {
    term: 'Reading one disc at a time',
    say: 'This network reads the discs one by one, biggest first, carrying a small note from each disc to the next. Because it uses the same weights for every disc, it works for a tower of any size. This is a recurrent network.',
    picture: { kind: 'flow', boxes: ['disc 4', 'disc 3', 'disc 2', 'disc 1', 'move'], note: 'a note is passed along' },
    see: 'Inside: the lit note in each column, joined by a line.',
  },
  {
    term: 'Backpropagation',
    say: 'When the network picks the wrong move, the error is traced backwards through the chain, step by step, to find which weights were to blame. Each of those is nudged a little, say from two to one point nine.',
    picture: { kind: 'flow', boxes: ['in', 'w', 'w', 'w', 'wrong'], backwards: true, note: 'blame travels backwards' },
    see: 'Watch, stage 3: orange shows the blame, then the changed weights.',
  },
  {
    term: 'A rule or a memory',
    say: 'A learner can memorise the positions it has seen, or find the rule behind them. Memorising gets hard fast, because the number of positions triples with every disc. Only a bigger, unseen puzzle tells the two apart.',
    picture: { kind: 'bars', labels: ['practised sizes', 'a new size (memory)', 'a new size (rule)'], from: [1, 1, 1], to: [1, 0.16, 1], note: 'test on what it has not seen' },
    see: 'Tries: "Test it" on a size it has not reached yet.',
  },
  {
    term: 'Starting small',
    say: 'It begins with one disc and moves up only when it has mastered a size. On a large puzzle, a beginner would almost never reach the end, and would have nothing to learn from.',
    picture: { kind: 'flow', boxes: ['1', '2', '3', '4', '5'], note: 'one size at a time' },
    see: 'The row of numbers above the board.',
  },
  {
    term: 'Hyperparameters',
    say: 'Some numbers are chosen by the designer, not learned: how big each correction is, how much to practise, how much memory the network has. They are called hyperparameters, and choosing them well is half the work.',
    picture: { kind: 'bars', labels: ['too small', 'about right', 'too big'], from: [0.5, 0.5, 0.5], to: [0.08, 0.95, 0.4], note: 'measure, then choose' },
    see: 'Design: change them under Settings, and read how each was chosen under Why this design.',
  },
];

const RIVER = [
  {
    term: 'Positions and moves',
    say: 'A puzzle is a set of positions and the moves between them. Here a position is who stands on which bank, and a move is who crosses with the farmer.',
    picture: { kind: 'flow', boxes: ['start', 'cross', 'cross', 'cross', 'goal'], note: 'seven crossings at best' },
    see: 'The board, and the status line under it.',
  },
  {
    term: 'The same learner',
    say: 'Nothing in the learner was changed for this puzzle. It still tries, pays one per move, keeps its notebook, and trains a model from it. Only the rules are new.',
    picture: { kind: 'flow', boxes: ['try', 'cost', 'notebook', 'study', 'try'], note: 'one learner, many puzzles' },
    see: 'Watch: the same three stages as Tower of Hanoi.',
  },
  {
    term: 'When memory is enough',
    say: 'This puzzle has only ten safe positions, and it never grows. A model that simply remembers the best move for each one learns it almost at once.',
    picture: { kind: 'cards', count: 10, note: 'ten positions, all remembered' },
    see: 'Design: choose the lookup table and compare the runs.',
  },
  {
    term: 'Choosing the model',
    say: 'A model that finds rules is worth its extra effort only when the problem is too big to remember, or keeps growing. Match the model to the problem.',
    picture: { kind: 'bars', labels: ['lookup table', 'dense network', 'note reader'], from: [0.5, 0.5, 0.5], to: [0.04, 0.04, 0.4], note: 'attempts needed here (shorter is better)' },
    see: 'Design: step 2 of Why this design has the measurements.',
  },
];

const DIGITS = [
  {
    term: 'Supervised learning',
    say: 'Every training picture comes with its correct answer. The model answers, is told how wrong it was, and is corrected. No trial and error is needed.',
    picture: { kind: 'flow', boxes: ['picture', 'answer', 'label', 'error', 'correct'], note: 'learn from labelled examples' },
    see: 'Watch: each correction uses sixteen labelled pictures.',
  },
  {
    term: 'A picture is numbers',
    say: 'To a network, a picture is a grid of numbers, one for each pixel, saying how much ink is there. Here that is eight by eight: sixty-four numbers.',
    picture: { kind: 'grid', mode: 'pixels', note: '64 numbers' },
    see: 'The picture at the top of the lesson.',
  },
  {
    term: 'A filter (convolution)',
    say: 'A filter is a small pattern, three pixels by three. It is slid over the whole picture, and wherever the picture matches the pattern, it responds. A filter for upright strokes gives a high number on a one, and a low number on a lying stroke. One filter finds its stroke anywhere.',
    picture: { kind: 'grid', mode: 'window', note: 'the same small pattern, everywhere' },
    see: 'Inside: the six filters and where each one fired.',
  },
  {
    term: 'Pooling',
    say: 'After a filter has looked everywhere, only the strongest response in each small block is kept. If four neighbours are one, seven, three and two, only the seven stays. The picture gets smaller, and small shifts matter less.',
    picture: { kind: 'grid', mode: 'blocks', note: 'keep the strongest of each block' },
    see: 'Inside: the bottom row of small squares.',
  },
  {
    term: 'Ten answers at once',
    say: 'The network does not name one digit. It gives each of the ten digits a share of belief, and the shares add up to one whole. For a sloppy seven that may be eighty percent seven, fifteen percent one, and five percent all the others together. The largest share is its answer.',
    picture: { kind: 'bars', labels: ['is it a 3?', 'is it a 5?', 'is it an 8?'], from: [0.33, 0.33, 0.33], to: [0.1, 0.15, 0.75], note: 'belief shared between answers' },
    see: 'The ten bars beside the picture.',
  },
  {
    term: 'The error, and each correction',
    say: 'The error is how far those ten beliefs are from the true label. If a seven got only eighty percent, twenty percent are missing. Backpropagation traces the error back to every weight, and each weight moves a small step to reduce it. The size of that step is the learning rate.',
    picture: { kind: 'bars', labels: ['error at first', 'after 100', 'after 600'], from: [1, 1, 1], to: [1, 0.35, 0.1], note: 'small steps downhill' },
    see: 'Test: "Teach it this one" makes a single correction you can see.',
  },
  {
    term: 'Batches',
    say: 'It does not correct itself after every single picture. It looks at a small batch, here sixteen, and makes one correction from their average. That is steadier.',
    picture: { kind: 'cards', count: 16, note: 'sixteen pictures, one correction' },
    see: 'Watch: the count of corrections so far.',
  },
  {
    term: 'Accuracy',
    say: 'Accuracy is the share of answers it gets right. Ninety right out of a hundred is ninety percent. The share it gets wrong is called the error rate. Guessing among ten digits would score about ten percent.',
    picture: { kind: 'bars', labels: ['guessing', 'after a little training', 'after more training'], from: [0.1, 0.1, 0.1], to: [0.1, 0.7, 0.95], note: 'share of answers that are right' },
    see: 'Scores: accuracy on training pictures, unseen pictures and moved pictures.',
  },
  {
    term: 'Overfitting',
    say: 'Given only a few pictures, a network can learn them by heart, which is called overfitting. It may get all of those right, and only sixty of a hundred new ones. So always judge by pictures that were held back.',
    picture: { kind: 'bars', labels: ['on its 20 pictures', 'on new pictures'], from: [0.1, 0.1], to: [1, 0.63], note: 'memorised, not learned' },
    see: 'Design: step 6 of Why this design lets you try twenty pictures.',
  },
  {
    term: 'Which mistakes it makes',
    say: 'One number cannot say what goes wrong. A confusion matrix counts, for every digit, what it was mistaken for. It might show that fours are often read as nines, which tells you what to fix.',
    picture: { kind: 'bars', labels: ['a 4 read as 4', 'a 4 read as 9', 'a 4 read as 1'], from: [0.33, 0.33, 0.33], to: [0.88, 0.09, 0.03], note: 'where the mistakes go' },
    see: 'Scores: "Which digits it mixes up".',
  },
  {
    term: 'Something a little different',
    say: 'Move a digit by one pixel, and the score falls from about ninety five to about fifty in a hundred, unless the training pictures were nudged around too. A model only copes with the kinds of change it has been shown.',
    picture: { kind: 'grid', mode: 'nudge', note: 'the same digit, moved' },
    see: 'Test: "Move it a pixel". Design: moved copies.',
  },
  {
    term: 'Plain memory',
    say: 'The simplest model keeps every picture and answers with the label of the closest match. On this small set it is the most accurate, but it must store and search everything.',
    picture: { kind: 'cards', count: 12, note: 'find the closest stored picture' },
    see: 'Design: choose "Nearest example" and compare.',
  },
];

// The optional first class, for anyone who wants the basics before a lesson.
const BASICS = [
  {
    term: 'What is AI?',
    say: 'Most programs follow rules that a person wrote down. Much of today\'s AI is different. Nobody writes the rules for its task. The program works them out, from examples or from trying things.',
    picture: { kind: 'flow', boxes: ['examples', 'learning', 'rules', 'answers'], note: 'it finds the rules itself' },
    see: 'Every lesson in this app shows a program doing exactly this.',
  },
  {
    term: 'Learning from examples',
    say: 'Show a child many cats and many dogs, and soon they can tell a new cat from a new dog. A machine learns in a similar way. It needs enough good examples to find the pattern.',
    picture: { kind: 'cards', count: 12, note: 'many examples, one pattern' },
    see: 'Handwritten digits: it learns from twelve hundred pictures.',
  },
  {
    term: 'Everything becomes numbers',
    say: 'A machine can only work with numbers. So a picture becomes a grid of numbers, one for each dot. Zero can stand for a white dot, one for a black dot, and one half for a grey one. Sounds and words are turned into numbers too.',
    picture: { kind: 'grid', mode: 'pixels', note: 'a picture is a grid of numbers' },
    see: 'Handwritten digits: the picture at the top is sixty-four numbers.',
  },
  {
    term: 'A model',
    say: 'A model is a machine with many small dials. Numbers go in, the dials change them step by step, and an answer comes out. Say one dial stands on two, and doubles what goes in, so three becomes six. Turn the dial to four, and three becomes twelve.',
    picture: { kind: 'flow', boxes: ['in', 'dial', 'dial', 'dial', 'out'], note: 'the dials decide the answer' },
    see: 'In the lessons, the dials are called weights.',
  },
  {
    term: 'Training',
    say: 'Training is how the dials, called parameters, get set. The model makes a guess, say seven. The right answer is ten, so the guess is three too low. Each dial is turned a tiny bit, and the next guess is eight. Then it does that again, thousands of times.',
    picture: { kind: 'flow', boxes: ['guess', 'check', 'adjust', 'guess', 'check'], note: 'guess, check, adjust, repeat' },
    see: 'Press Train or Play in any lesson and watch it happen.',
  },
  {
    term: 'Mistakes are the teacher',
    say: 'How wrong a guess is, we call the error, or the loss. If the guess is seven and the right answer is ten, the error is three. A big error means a big change to the dials. As training goes on, the error gets smaller. So every mistake tells the model how to improve.',
    picture: { kind: 'bars', labels: ['error at the start', 'after some training', 'after more training'], from: [1, 1, 1], to: [1, 0.4, 0.1], note: 'the error shrinks' },
    see: 'The lessons show the error or the score changing as it learns.',
  },
  {
    term: 'The real test',
    say: 'Answering questions you have already seen proves little. So a model is tested on examples it has never seen before. Say it names all of a hundred known pictures, but only sixty of a hundred new ones. Then sixty is the score that counts: it shows how well the model generalises.',
    picture: { kind: 'bars', labels: ['examples it studied', 'new examples'], from: [0.2, 0.2], to: [0.98, 0.9], note: 'judge it on new examples' },
    see: 'Handwritten digits: the score on pictures it has never seen.',
  },
  {
    term: 'Three ways to learn',
    say: 'A model can learn from examples that come with answers, which is supervised learning. It can learn by trying things and seeing what works, like learning a game, which is reinforcement learning. Or it can look for groups in examples that have no answers at all, which is unsupervised learning.',
    picture: { kind: 'flow', boxes: ['with answers', 'by trying', 'finding groups'], note: 'supervised, reinforcement, unsupervised' },
    see: 'Digits learns with answers. The puzzles learn by trying.',
  },
  {
    term: 'Where to go next',
    say: 'That is all you need to begin. Try the quiz to check yourself, then pick a lesson. Each one starts by explaining its own ideas, and then lets you watch a model learn.',
    picture: { kind: 'flow', boxes: ['ideas', 'watch', 'look inside', 'quiz', 'change it'], note: 'every lesson works this way' },
    see: 'The Quiz tab here, then the lessons on the home screen.',
  },
];

// A class on the kinds of network and when to choose each.
const NETWORKS = [
  {
    term: 'Why there are different networks',
    say: 'Every network is a chain of simple steps with weights. What differs is how the steps are wired together, and the wiring is chosen to match the shape of the data. Some names describe the wiring. Others, like autoencoder, describe the job a network is trained to do.',
    picture: { kind: 'flow', boxes: ['numbers', 'pictures', 'sequences', 'choices'], note: 'match the network to the data' },
    see: 'The lessons on the home screen each use a different kind.',
  },
  {
    term: 'Dense network',
    say: 'In a dense network every input is connected to every unit. It assumes nothing about how the inputs are laid out, so it suits plain rows of numbers, such as the size and age of a house. It is the usual first thing to try.',
    picture: { kind: 'flow', boxes: ['inputs', 'units', 'units', 'answer'], note: 'everything connects to everything' },
    see: 'Tower of Hanoi and Handwritten digits both let you pick a dense network.',
  },
  {
    term: 'Convolutional network',
    say: 'A convolutional network slides small filters over its input. One filter finds its pattern wherever it appears. Choose it for pictures, and for anything laid out on a grid where nearby points belong together.',
    picture: { kind: 'grid', mode: 'window', note: 'small filters, used everywhere' },
    see: 'Handwritten digits, Inside tab.',
  },
  {
    term: 'Recurrent network',
    say: 'A recurrent network reads its input one piece at a time and carries a memory along. The same weights are used at every step, so the input can be any length. Choose it for sequences: sound, moves in a game, or short pieces of text.',
    picture: { kind: 'flow', boxes: ['read', 'remember', 'read', 'remember', 'answer'], note: 'one piece at a time, with a memory' },
    see: 'Tower of Hanoi: the note reader is a small recurrent network.',
  },
  {
    term: 'Attention and transformers',
    say: 'Attention lets every piece of the input look directly at every other piece, and decide which ones matter. Networks built on it are called transformers. They are the choice for language, and are what large language models are made of.',
    picture: { kind: 'cards', count: 9, note: 'each piece looks at the others' },
    see: 'Where to look is the lesson about attention.',
  },
  {
    term: 'Autoencoder',
    say: 'An autoencoder squeezes its input into a few numbers and then rebuilds it. It needs no labels. Choose it to compress data, to remove noise, or to spot something unusual, because unusual things rebuild badly.',
    picture: { kind: 'flow', boxes: ['picture', 'squeeze', 'few numbers', 'rebuild', 'picture'], note: 'squeeze, then rebuild' },
    see: 'Squeeze and rebuild trains one.',
  },
  {
    term: 'Generative networks',
    say: 'Some networks make new things. In a generative adversarial network, one network produces fakes and another tries to catch them, and each improves the other. Choose a generative network to create pictures, sound or text.',
    picture: { kind: 'flow', boxes: ['forger', 'fake', 'detective', 'verdict'], note: 'two networks compete' },
    see: 'Forger and detective trains such a pair.',
  },
  {
    term: 'When not to use a network',
    say: 'A network is not always the answer. If the problem is small and fixed, a lookup table can be better. If you have little data, comparing with stored examples can be better. Start simple, and add power only when the simple way fails.',
    picture: { kind: 'bars', labels: ['lookup table', 'stored examples', 'neural network'], from: [0.3, 0.3, 0.3], to: [0.2, 0.5, 1], note: 'effort to build and train' },
    see: 'River crossing: the lookup table wins. Handwritten digits: stored examples score highest.',
  },
  {
    term: 'How to choose',
    say: 'Ask what the data looks like. Rows of numbers: dense. Pictures: convolutional. Sequences: recurrent, or a transformer if there is a lot of data. Then ask what the job is. Spotting the unusual with no labels: an autoencoder. Making new things: a generative network. Then measure, and compare with something simpler.',
    picture: { kind: 'flow', boxes: ['data shape', 'pick', 'train', 'measure', 'compare'], note: 'choose, then check with measurements' },
    see: 'The Design tab of each lesson shows this checking being done.',
  },
];

const CONCEPTS = { basics: BASICS, networks: NETWORKS, hanoi: HANOI, river: RIVER, digits: DIGITS, ...require('./courses').IDEAS };
for (const lesson of TRAINED) CONCEPTS[lesson.key] = lesson.ideas;
addIdeas(CONCEPTS); // and the words for each class, as `lesson@class`

module.exports = { CONCEPTS };
