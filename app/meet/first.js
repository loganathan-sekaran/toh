// The two pages in front of each explanation in models.js, for somebody who has never heard of the model.
//   what: [title, a plain definition with an example from life], look: the drawing of that example
//   why: what it is good for, and what it has to do with the lesson before it, uses: three of its uses, by name
// For drawings see core/diagram.js.
const box = (x, y, text, tone, more = {}) => ({ x, y, text, tone, ...more });
const round = (x, y, text, tone) => ({ x, y, text, tone, kind: 'round' });
const LEFT = [[-0.7, -0.5], [-0.45, -0.7], [-0.6, -0.1], [-0.3, -0.35], [-0.75, 0.25], [-0.2, -0.75], [-0.05, -0.45]], RIGHT = [[0.7, 0.5], [0.45, 0.7], [0.65, 0.1], [0.3, 0.35], [0.05, 0.75], [0.75, -0.3], [0.4, 0.05]];
const BEND = [[-0.95, 0.75], [-0.6, 0.6], [-0.3, 0.3], [0, 0], [0.25, -0.35], [0.45, -0.7], [0.5, -0.95]];
const GROUPS = [[-0.6, 0.5], [-0.42, 0.68], [-0.72, 0.65], [0.55, 0.5], [0.68, 0.32], [0.45, 0.68], [-0.1, -0.55], [-0.25, -0.4], [0.05, -0.7]];

module.exports = {
  boundary: {
    what: ['What is a decision boundary?', 'It is the border that a model draws between two groups. Think of mail. Each dot is a message, placed by how many links and how many capital letters it has. On one side of the border lies spam, on the other side good mail.'],
    look: { parts: { map: { x: 26, y: 24, kind: 'dots', w: 132, dots: [...LEFT.map(([a, b]) => [a, b, 0]), ...RIGHT.map(([a, b]) => [a, b, 1])], line: BEND, label: 'each dot is a message', under: true }, spam: box(76, 12, 'spam', 'orange', { label: 'this side' }), good: box(76, 38, 'good mail', 'blue', { label: 'that side' }) }, wires: [['map', 'spam'], ['map', 'good']] },
    why: 'For every question with two answers: is it spam, is somebody ill, will it rain? The single neuron guessed a number, a price. This model chooses a side. One neuron can only draw a straight border, so a few of them work together to bend it.',
    uses: ['spam or not', 'ill or healthy', 'rain or dry'],
  },
  flowers: {
    what: ['What is a classifier?', 'A classifier looks at something and says which kind it is. Here it is a flower. From two measurements of a petal, the model says which of three kinds of iris it is. Such a kind is called a class.'],
    look: { parts: { flower: { x: 15, y: 25, kind: 'picture', name: 'iris_mid', w: 90, label: 'which one is it?' }, one: box(74, 9, 'Setosa', 'blue'), two: box(74, 25, 'Versicolor', 'green'), three: box(74, 41, 'Virginica', 'purple') }, wires: [['flower', 'one'], ['flower', 'two'], ['flower', 'three']] },
    why: 'For sorting things into kinds. The decision boundary had two sides. Here there are three kinds, and there could be a hundred. So the model does not only name one of them. It gives each kind a chance, and the highest one wins.',
    uses: ['which fruit?', 'which language?', 'which illness?'],
  },
  tree: {
    what: ['What is a decision tree?', 'It is a list of questions with yes or no, asked one after the other. Is it raining? Yes: take the umbrella. No: is it cold? Yes: take the coat. Each answer leads on to the next question, until you reach a decision.'],
    look: { parts: { rain: box(20, 25, 'raining?', 'purple'), umbrella: box(80, 9, 'umbrella', 'green'), cold: box(52, 38, 'cold?', 'purple'), coat: box(86, 26, 'coat', 'green'), shirt: box(86, 43, 'T-shirt', 'green') }, wires: [['rain', 'umbrella'], ['rain', 'cold'], ['cold', 'coat'], ['cold', 'shirt']] },
    why: 'For decisions that people want to follow. Anybody can read a tree from top to bottom and see why it said no. The task is that of the decision boundary, dots of two colours. But this model asks questions, and has no neurons at all.',
    uses: ['give a loan?', 'who is seen first?', 'which plant?'],
  },
  clusters: {
    what: ['What is clustering?', 'It means putting things that are alike into groups, when nobody has said which groups there are. Think of a box of mixed buttons. You need no names to sort them. You just see which ones belong together.'],
    look: { parts: { mixed: { x: 23, y: 26, kind: 'dots', w: 124, dots: GROUPS.map(([a, b]) => [a, b, 6]), label: 'all mixed' }, sorted: { x: 77, y: 26, kind: 'dots', w: 124, dots: GROUPS.map(([a, b], i) => [a, b, Math.floor(i / 3)]), label: 'sorted into groups' } }, wires: [['mixed', 'sorted']] },
    why: 'For finding order in things that nobody has sorted yet. The models before learned from examples with the right answer. This one gets no answers, only the things themselves. That is called unsupervised learning.',
    uses: ['kinds of customers', 'photos of one face', 'news on one topic'],
  },
  digits: {
    what: ['What is an image network?', 'It is a network for pictures. It slides small windows over the picture and looks for strokes and corners. From what it finds, it says what is in the picture. Its full name is convolutional neural network, or CNN.'],
    look: { parts: { picture: { x: 17, y: 26, kind: 'pixels', w: 96, label: 'a picture' }, find: box(52, 26, 'strokes,\ncorners', 'teal', { label: 'what it finds' }), says: box(84, 26, 'a seven', 'green', { label: 'what it says' }) }, wires: [['picture', 'find'], ['find', 'says']] },
    why: 'For everything that has to be seen. The flower model got two numbers. A picture is hundreds or millions of numbers, and what counts is how they lie side by side. That is why this network looks at small pieces first.',
    uses: ['read addresses', 'see road signs', 'look at X-rays'],
  },
  squeeze: {
    what: ['What is an autoencoder?', 'It is a network that copies its input, but only through a very narrow gap. Imagine you describe a face in two words, and a friend draws it from those words. You would have to pick the words that matter most.'],
    look: { parts: { face: { x: 14, y: 26, kind: 'pixels', w: 76, label: 'picture' }, words: box(50, 26, 'two\nnumbers', 'purple', { label: 'narrow gap' }), copy: { x: 86, y: 26, kind: 'pixels', w: 76, pale: true, label: 'copy' } }, wires: [['face', 'words'], ['words', 'copy']] },
    why: 'For keeping what matters and leaving out the rest. It makes data small and cleans old pictures. It also finds what is odd, because odd things are copied badly. The network for digits needed labels. This one needs none.',
    uses: ['make data small', 'clean old photos', 'find odd parts'],
  },
  letters: {
    what: ['What is a recurrent network?', 'It is a network that reads one piece after the other and remembers what came before, as you do while you read this sentence. Here the pieces are letters. It has to guess which letter comes next.'],
    look: { parts: { read: { x: 20, y: 26, kind: 'words', w: 120, words: ['m', 'i', 'l'], tone: 'orange', label: 'read so far' }, keep: box(52, 26, 'memory', 'purple', { label: 'it keeps' }), next: box(83, 26, 'l', 'green', { label: 'what comes next?', size: 18 }) }, wires: [['read', 'keep'], ['keep', 'next']] },
    why: 'For things that come in an order. The networks before looked at one thing and then forgot it. This one carries a memory from step to step. When it has learned, it can make up new names, letter by letter.',
    uses: ['speech', 'music', 'weather, day by day'],
  },
  meanings: {
    what: ['What is an embedding?', 'An embedding turns a word into numbers, so that words with a like meaning get like numbers. Think of a map of words. Cat and dog are neighbours on it, and car lives far away.'],
    look: { parts: { map: { x: 26, y: 25, kind: 'dots', w: 150, dots: [[-0.55, 0.45, 1, 1], [-0.3, 0.62, 1, 1], [0.55, -0.4, 0, 1], [0.35, -0.6, 0, 1]], line: [] }, pets: box(75, 11, 'cat, dog', 'orange', { label: 'near each other' }), cars: box(75, 38, 'car, bus', 'blue', { label: 'far from the pets' }) }, wires: [['map', 'pets'], ['map', 'cars']] },
    why: 'A computer can only work with numbers, so every chatbot, translator and search begins with this step. Nobody draws the map by hand. The model finds it by itself, from which words stand close together in sentences.',
    uses: ['search by meaning', 'translate', 'chatbots'],
  },
  mood: {
    what: ['What is sentiment analysis?', 'It means finding out from a text whether somebody is happy or not. You read "the film was great" and know it at once. The model has to learn it, from many sentences that are marked as happy or sad.'],
    look: { parts: { text: { x: 24, y: 25, kind: 'words', w: 130, words: ['the', 'film', 'was', 'great'], mark: [3], label: 'somebody writes' }, happy: box(78, 12, 'happy', 'green'), sad: box(78, 38, 'sad', 'blue') }, wires: [['text', 'happy'], ['text', 'sad']] },
    why: 'For reading more than people can. A shop sorts thousands of reviews with it, and a help desk sees who is angry first. There are two sides again, as with the decision boundary. But now words go in, and not the place of a dot.',
    uses: ['sort reviews', 'answer mail first', 'watch opinions'],
  },
  attention: {
    what: ['What is attention?', 'It means deciding what to look at. When somebody asks what Ben has, you look at Ben and not at the others. An attention model learns to do this. It gives a share of its attention to each item, and most to the one that matters.'],
    look: { parts: { ask: box(18, 25, 'What does\nBen have?', 'orange', { label: 'question' }), ann: box(78, 9, 'Ann: 3'), ben: box(78, 25, 'Ben: 7', 'green'), cem: box(78, 41, 'Cem: 1') }, wires: [['ask', 'ben']] },
    why: 'It is the main part of chatbots and translators. In "the cat slept because it was tired", they have to look back to see that "it" is the cat. A network with a memory forgets what was long ago. Attention can look at everything at once.',
    uses: ['chatbots', 'translators', 'long texts'],
  },
  maze: {
    what: ['What is learning by reward?', 'It is learning by trying, with a reward for what goes well. A dog learns a trick like this. Nobody can explain it to the dog, but there is a treat at the end. The full name is reinforcement learning.'],
    look: { parts: { tries: box(17, 25, 'try\nsomething', 'blue', { label: 'learner' }), good: box(52, 11, 'a treat', 'green', { label: 'went well' }), bad: box(52, 39, 'no treat', 'grey', { label: 'went badly' }), next: box(86, 25, 'do more\nof it', 'purple', { label: 'next time', size: 12 }) }, wires: [['tries', 'good'], ['tries', 'bad'], ['good', 'next']] },
    why: 'For tasks where nobody can say what the right step is, only whether it went well in the end. Many models before were shown right answers. This one is put into a maze and has to find the way out by itself.',
    uses: ['play games', 'teach robots to walk', 'cool a building'],
  },
  river: {
    what: ['What is this puzzle?', 'A farmer has to bring a wolf, a goat and a cabbage over a river. The boat carries only one of them. Left alone, the wolf eats the goat, and the goat eats the cabbage. The model has to find a safe order.'],
    look: { parts: { left: { x: 21, y: 25, kind: 'words', w: 100, words: ['wolf', 'goat', 'cabbage'], tone: 'orange', label: 'this bank' }, boat: box(53, 25, 'boat', 'blue', { label: 'one at a time' }), right: box(85, 25, 'all safe', 'green', { label: 'other bank' }) }, wires: [['left', 'boat'], ['boat', 'right']] },
    why: 'It is a small example of planning. Sometimes you have to take a step back to get on: here something has to come back in the boat. As in the maze, the learner finds the way by trying. Then a network studies what it found.',
    uses: ['plan a route', 'robots in a store', 'puzzles and games'],
  },
  hanoi: {
    what: ['What is this puzzle?', 'A tower of discs has to move from the first peg to the last. Only one disc moves at a time, and a larger one may never lie on a smaller one. With three discs, seven moves are enough.'],
    look: { parts: { tower: { x: 20, y: 25, kind: 'picture', name: 'tower3', w: 110, label: 'first peg' }, moves: box(55, 25, '7 moves', 'blue', { label: 'at least' }), there: box(86, 25, 'last peg', 'green', { label: 'goal' }) }, wires: [['tower', 'moves'], ['moves', 'there']] },
    why: 'It shows whether a model has found a rule or only learned moves by heart. It practises with small towers, and then it gets a taller one that it has never seen. To manage new cases is called generalising. All training aims at it.',
    uses: ['find a rule', 'solve new cases', 'plan many steps'],
  },
  chess: {
    what: ['What is a chess engine?', 'It is a program that chooses chess moves. It looks at what could come next and gives each position a number: how likely is it to win from here? Then it plays the move that leads to the best number.'],
    look: { parts: { board: { x: 16, y: 26, kind: 'grid', rows: ['#.#.#.', '.#x#.#', '#.#.#.', '.#.#.#', '#.S.#.', '.#.#.#'], w: 96, label: 'position' }, a: box(60, 9, 'move A', 'grey'), b: box(60, 25, 'move B', 'green'), d: box(60, 41, 'move C', 'grey'), best: box(88, 25, '62%\nto win', 'green', { label: 'best', size: 12 }) }, wires: [['board', 'a'], ['board', 'b'], ['board', 'd'], ['b', 'best']] },
    why: 'Chess has been a test for thinking machines for more than seventy years. The same idea plays other games: judge a position, then choose. As in the maze there is a reward, but it comes only at the end of a game, for winning.',
    uses: ['chess and Go', 'practise with it', 'judge a plan'],
  },
  gan: {
    what: ['What is a GAN?', 'It is two networks that play against each other. One is a forger that makes fakes. The other is a detective that has to tell the fakes from real ones. Each gets better because the other does, until the fakes look real.'],
    look: { parts: { forger: { x: 18, y: 25, kind: 'picture', name: 'forger', w: 100, label: 'makes fakes' }, fake: box(50, 25, 'real or\nfake?', 'orange', { label: 'a picture' }), detective: { x: 83, y: 25, kind: 'picture', name: 'detective', w: 100, label: 'finds fakes' } }, wires: [['forger', 'fake'], ['detective', 'fake']] },
    why: 'For making something new. The models before said something about data, and this one makes data. Such pairs made the first photos of people who do not exist. Here they make dots, so that you can watch how the fakes improve.',
    uses: ['made-up faces', 'game worlds', 'sharper photos'],
  },
  diffusion: {
    what: ['What is a diffusion model?', 'It makes a picture by cleaning. It begins with pure noise, like an old television without a signal. Then it takes away a little of the noise, again and again, until a picture is left.'],
    look: { parts: { noise: { x: 16, y: 26, kind: 'dots', w: 88, dots: [[-0.7, 0.6, 1], [0.6, 0.7, 1], [0.1, 0.2, 1], [-0.4, -0.6, 1], [0.7, -0.5, 1], [-0.75, -0.1, 1], [0.3, -0.75, 1], [0.75, 0.1, 1], [-0.2, 0.75, 1], [-0.1, -0.25, 1]], label: 'only noise' }, less: { x: 50, y: 26, kind: 'dots', w: 88, dots: [[-0.6, 0.5, 1], [0.55, 0.6, 1], [0.05, 0.35, 1], [-0.45, -0.35, 1], [0.55, -0.3, 1], [-0.7, 0.1, 1], [0.15, -0.65, 1], [0.7, 0.2, 1], [-0.3, 0.7, 1], [0.35, -0.5, 1]], label: 'a little less' }, heart: { x: 84, y: 26, kind: 'dots', w: 88, dots: [[-0.6, 0.35, 1], [-0.35, 0.6, 1], [0, 0.3, 1], [0.35, 0.6, 1], [0.6, 0.35, 1], [0.55, 0, 1], [0.3, -0.35, 1], [0, -0.65, 1], [-0.3, -0.35, 1], [-0.55, 0, 1]], label: 'a heart' } }, wires: [['noise', 'less'], ['less', 'heart']] },
    why: 'Most programs that paint a picture from your words work like this. The forger and the detective had the same aim, but such a pair easily falls out of balance. Here a single network has one simple task: to say what is noise.',
    uses: ['pictures from words', 'repair a photo', 'short films'],
  },
  tokens: {
    what: ['What is a token?', 'A token is a piece of text, often a word or a part of a word. Before a chatbot reads anything, the text is cut into such pieces, and each piece gets a number. So "walking" may become "walk" and "ing".'],
    look: { parts: { text: box(17, 25, 'walking', 'orange', { label: 'text' }), pieces: { x: 51, y: 25, kind: 'words', w: 100, words: ['walk', 'ing'], tone: 'blue', label: 'two tokens' }, numbers: box(84, 25, '512, 37', 'purple', { label: 'their numbers' }) }, wires: [['text', 'pieces'], ['pieces', 'numbers']] },
    why: 'Every chatbot begins with this step, and its use is often paid by the token. Whole words would be far too many, and single letters say too little. So one looks for good pieces in between, just by counting.',
    uses: ['chatbots', 'translators', 'counting the price'],
  },
  nextword: {
    what: ['What is a language model?', 'It is a model that says which word comes next. You know it from your phone, which offers three words while you type. Take one, ask again and again, and a sentence appears. A chatbot writes in just this way.'],
    look: { parts: { typed: { x: 22, y: 25, kind: 'words', w: 110, words: ['see', 'you'], label: 'you type' }, a: box(76, 9, 'soon', 'green'), b: box(76, 25, 'later', 'blue'), d: box(76, 41, 'there', 'blue') }, wires: [['typed', 'a'], ['typed', 'b'], ['typed', 'd']] },
    why: 'For everything that writes. The letter model guessed the next letter. This one guesses whole words. To do that well, it has to pick up facts on the way, such as which city belongs to France.',
    uses: ['chatbots', 'finish a sentence', 'write programs'],
  },
  rag: {
    what: ['What is RAG?', 'It is a chatbot with a library. Before it answers, it looks for the notes that fit your question, and then it answers from them. It is like an exam in which you may open your books.'],
    look: { parts: { ask: box(17, 12, 'your\nquestion', 'orange'), books: box(17, 38, 'library', undefined, { label: 'open books', under: true }), notes: box(54, 25, 'notes\nthat fit', 'purple'), answer: box(86, 25, 'answer', 'green') }, wires: [['ask', 'notes'], ['books', 'notes'], ['notes', 'answer']] },
    why: 'A language model alone knows only what it was trained on, and it makes things up when it does not know. With notes in hand that happens less, and it can show where it read the answer. Companies use it for their own papers.',
    uses: ['ask a handbook', 'answer customers', 'search the law'],
  },
  agent: {
    what: ['What is an agent?', 'It is a program that gets a goal and works towards it by itself. It thinks about what is missing, uses a tool such as a calculator or a search, looks at the result, and goes on until the goal is reached.'],
    look: { parts: { goal: box(14, 25, 'goal', 'orange'), think: box(42, 25, 'think', 'purple'), tool: box(74, 11, 'use a tool', 'blue'), look: box(74, 39, 'look at it', 'teal') }, wires: [['goal', 'think'], ['think', 'tool'], ['tool', 'look'], ['look', 'think']] },
    why: 'For work that takes several steps. A language model alone can only write text. With tools it can also do things, such as search or calculate. That makes it useful, and it is why people must decide what it may do.',
    uses: ['plan a trip', 'find a fault', 'gather facts'],
  },
};
