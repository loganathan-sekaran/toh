// What each model is, explained before it is trained. Each has a drawing (`parts` on a field of 100 by 50, see core/diagram.js, and `wires`
// between them) and pages that go through it. `role` says which question a page answers, so that no model leaves one out:
//   what, why, model, input, learned, output, truth, error, back, rate, round
// The first two come from first.js and have drawings of their own (`own`).
// Where a model has no such thing, the page says what takes its place. One neuron has a drawing of its own, see
// lessons/line-model.js. The numbers in the texts are those of the settings a lesson begins with.
const FIRST = require('./first');
const { newWords } = require('../core/words');
const CORNERS = [[-0.5, -0.5, 0], [-0.6, -0.35, 0], [-0.35, -0.6, 0], [0.5, 0.5, 0], [0.6, 0.35, 0], [0.4, 0.62, 0], [-0.5, 0.5, 1], [-0.35, 0.6, 1], [-0.62, 0.4, 1], [0.5, -0.5, 1], [0.38, -0.62, 1], [0.62, -0.38, 1]];
const RING = [...Array.from({ length: 10 }, (_, k) => [0.72 * Math.cos(k * 0.63), 0.72 * Math.sin(k * 0.63), 0]), [0, 0.1, 1], [0.15, -0.1, 1], [-0.15, -0.05, 1], [0.05, 0.25, 1]];
const p = (role, name, say, more = {}) => ({ role, name, say, ...more });

const MODELS = {
  // ---- first models
  boundary: {
    parts: {
      input: { x: 11, y: 25, kind: 'column', n: 2, tone: 'orange', label: 'x and y' }, hidden: { x: 33, y: 25, kind: 'column', n: 4, tone: 'teal', label: 'hidden units' }, output: { x: 55, y: 25, kind: 'round', text: '0.31', label: 'output' },
      truth: { x: 86, y: 38, text: 'orange = 1', tone: 'orange', label: 'right answer', under: true }, error: { x: 86, y: 13, text: '0.31 - 1\n= -0.69', tone: 'red', label: 'error' },
    },
    wires: [['input', 'hidden'], ['hidden', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'In this lesson the dots are made up. Think of the orange ones as spam and the blue ones as good mail. A small network says for each place which it would be. In its middle work four hidden units, each a neuron like the one for the houses.', { lit: ['input', 'hidden', 'output'] }),
      p('input', 'Input', 'Two numbers go in: how far to the right the dot lies, and how far up. For a message that would be its links and its capital letters. That is all the network knows about it. It does not see the other dots.', { lit: ['input'] }),
      p('learned', 'Weights and biases', 'Every line has a weight, and every unit has a bias. Each hidden unit draws one line through the picture, and the output puts these lines together to a bent border. With four units there are 17 numbers to learn.', { lit: ['input', 'hidden', 'output'], run: [['input', 'hidden']] }),
      p('output', 'Output', 'One number between 0 and 1 comes out: how sure the network is that the dot is orange. 0 means surely blue, 1 surely orange, and 0.5 means that it cannot tell. The border lies where the output is 0.5.', { lit: ['input', 'hidden', 'output'], run: [['input', 'hidden'], ['hidden', 'output']] }),
      p('truth', 'Right answer', 'We know the group of each dot that it learns from. Blue counts as 0 and orange as 1. This dot is orange, so the output should have been 1.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'The error is the output minus the right answer, here 0.31 - 1 = -0.69: far too low. The loss puts it into one number that grows steeply when the network was sure and wrong.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'Backpropagation', 'The error goes back through the output to the hidden units. Each unit is blamed as much as its weight carried its answer forward. Then each line into that unit gets its own share. So all 17 numbers learn which way to move.', { lit: ['error', 'output', 'hidden', 'input'], back: [['error', 'output'], ['output', 'hidden'], ['hidden', 'input']] }),
      p('rate', 'Learning rate', 'It says how far each number moves against its blame, here 0.03. If it is too large, the border jumps about and never comes to rest. If it is too small, it hardly bends.', { lit: ['input', 'hidden', 'output'] }),
      p('round', 'One round', 'One correction uses 24 dots picked at random. It averages their blame and moves all the numbers once. After 600 such corrections the border runs between the groups. Watch it bend.', { lit: ['input', 'hidden', 'output', 'truth', 'error'], run: [['input', 'hidden'], ['hidden', 'output'], ['output', 'error']] }),
    ],
  },
  flowers: {
    parts: {
      flower: { x: 10, y: 25, kind: 'picture', name: 'iris_mid', w: 58 }, input: { x: 31, y: 25, text: '4.7 cm\n1.4 cm', label: 'petal' }, output: { x: 58, y: 25, kind: 'bars', bar: 22, bars: [['Setosa', 0.05], ['Versicolor', 0.7, true], ['Virginica', 0.25]], label: 'three chances' },
      truth: { x: 88, y: 39, text: 'Versicolor', tone: 'green', label: 'right answer', under: true }, error: { x: 88, y: 12, text: '1 - 0.70\n= 0.30', tone: 'red', label: 'error' },
    },
    wires: [['input', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This model names a flower from its measurements. There are three kinds of iris, so it has three neurons side by side, one for each kind. The one with the highest score wins.', { lit: ['flower', 'input', 'output'] }),
      p('input', 'Input', 'Two numbers go in: the length and the width of a petal, in centimetres. Before that they are brought to between -1 and 1, so that a long petal does not count more only because its number is larger.', { lit: ['flower', 'input'] }),
      p('learned', 'Weights and biases', 'Each kind has a weight for the length, a weight for the width, and a bias. That makes nine numbers for the three kinds. They say how much a long or a wide petal speaks for that kind.', { lit: ['input', 'output'], run: [['input', 'output']] }),
      p('output', 'Output', 'Three scores come out. The softmax turns them into chances that add up to one, for example 5, 70 and 25 percent. The highest one is the answer.', { lit: ['input', 'output'], run: [['input', 'output']] }),
      p('truth', 'Right answer', 'A botanist named each of the 150 flowers. The right answer is a 1 for that kind and a 0 for the others. The model learns from 100 flowers. The other 50 are kept back for the test.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'For each kind, the error is its chance minus the right answer. Versicolor got 0.70 and should have 1, so 0.30 is missing. The other two got chances that they should not have. The loss looks at how small the chance of the right kind was.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'How the error goes back', 'There is only one layer, so the way back is short. Each weight is blamed with the error of its kind times its input. The right kind is pulled up, and the two others are pushed down.', { lit: ['error', 'output', 'input'], back: [['error', 'output'], ['output', 'input']] }),
      p('rate', 'Learning rate', 'Each weight moves against its blame, here by a rate of 0.03. As there are only nine numbers, even a much larger rate works. With more layers that would soon go wrong.', { lit: ['input', 'output'] }),
      p('round', 'One round', 'One correction looks at 16 flowers picked at random. After 200 corrections the three coloured fields have found their borders. Watch the ringed flowers: those are still named wrongly.', { run: [['input', 'output'], ['output', 'error']] }),
    ],
  },
  tree: {
    parts: {
      input: { x: 13, y: 25, kind: 'dots', dots: RING, label: 'dots' }, ask: { x: 42, y: 12, text: 'left of 0.4?', tone: 'purple', label: 'question' }, yes: { x: 30, y: 38, kind: 'round', text: 'yes', tone: 'green' }, no: { x: 50, y: 38, kind: 'round', text: 'no', tone: 'red' },
      output: { x: 71, y: 38, text: 'orange', tone: 'orange', label: 'answer', under: true }, truth: { x: 90, y: 38, text: 'blue', tone: 'blue', label: 'real', under: true }, error: { x: 84, y: 12, text: 'how mixed?', tone: 'red', label: 'instead of an error' },
    },
    wires: [['input', 'ask'], ['ask', 'yes'], ['ask', 'no'], ['no', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'A decision tree is not a network. It has no neurons and no weights. It is a list of questions, and every answer leads to the next question, until a colour is named.', { lit: ['input', 'ask', 'yes', 'no', 'output'] }),
      p('input', 'Input', 'Two numbers go in, the place of a dot: how far right and how far up. Each question looks at only one of the two.', { lit: ['input'] }),
      p('learned', 'What it learns', 'It learns the questions. A question has two parts: which number to look at, and the value to compare it with, such as "left of 0.4". Nobody writes them. The tree finds them in the dots.', { lit: ['input', 'ask'], run: [['input', 'ask']] }),
      p('output', 'Output', 'At the end of the way stands a field. The output is the colour that most of the training dots in this field have. It also knows how many of them, and so how sure it is.', { lit: ['ask', 'yes', 'no', 'output'], run: [['ask', 'no'], ['no', 'output']] }),
      p('truth', 'Right answer', 'Every dot that it learns from has a colour. In this lesson one label in ten is wrong on purpose, as it happens in real data. So a tree that believes every label learns mistakes.', { lit: ['truth', 'output'] }),
      p('error', 'In place of the error', 'A tree asks: how mixed is this field? A field with one colour is perfect. Half blue and half orange is the worst. For every possible question it works out how mixed the two halves would be, and takes the best one.', { lit: ['input', 'ask', 'error'] }),
      p('back', 'Nothing goes back', 'There is no backpropagation here. A question that was asked once stays as it is. The tree only grows further down, with a new question where it helps the most.', { lit: ['ask', 'yes', 'no'], run: [['ask', 'yes'], ['ask', 'no']], together: true }),
      p('rate', 'In place of the rate', 'There is no learning rate either. What you set is how many questions the tree may ask. Too few, and its fields are coarse. Too many, and every wrong label gets a field of its own.', { lit: ['ask', 'error'] }),
      p('round', 'One round', 'One step adds one question: try all, take the best, cut the field in two. Here it stops after seven. Watch the fields appear, and read the questions below the picture.', { run: [['input', 'ask'], ['ask', 'yes'], ['ask', 'no']] }),
    ],
  },
  clusters: {
    parts: {
      input: { x: 16, y: 26, kind: 'dots', dots: [[-0.6, 0.5], [-0.45, 0.65], [-0.7, 0.6], [0.55, 0.5], [0.65, 0.35], [0.5, 0.65], [-0.5, -0.5], [-0.6, -0.35], [-0.35, -0.6]].map(([a, b]) => [a, b, 6]), label: 'customers', w: 84 },
      centres: { x: 47, y: 26, kind: 'dots', dots: [[-0.6, 0.5, 6], [-0.45, 0.65, 6], [0.55, 0.5, 6], [0.65, 0.35, 6], [-0.5, -0.5, 6], [-0.35, -0.6, 6], [-0.2, 0.3, 0, 1], [0.3, 0.1, 1, 1], [-0.2, -0.3, 2, 1]], label: 'centres', w: 84 },
      output: { x: 78, y: 26, kind: 'dots', dots: [[-0.6, 0.5, 0], [-0.45, 0.65, 0], [-0.7, 0.6, 0], [0.55, 0.5, 1], [0.65, 0.35, 1], [0.5, 0.65, 1], [-0.5, -0.5, 2], [-0.6, -0.35, 2], [-0.35, -0.6, 2], [-0.58, 0.58, 0, 1], [0.57, 0.5, 1, 1], [-0.48, -0.48, 2, 1]], label: 'groups', w: 84 },
    },
    wires: [['input', 'centres'], ['centres', 'output']],
    pages: [
      p('model', 'The model', 'This model finds groups in data that nobody has sorted. It is called k-means. It is not a network. It has only a few centres, and moves them until each stands in the middle of a group.'),
      p('input', 'Input', 'Each dot is a customer with two numbers, such as how often they come and how much they spend. No dot has a name or a colour. That is why it is called learning without labels.', { lit: ['input'] }),
      p('learned', 'What it learns', 'It learns where its centres stand: two numbers for each centre. You choose how many centres there are, here four. That number is the k in k-means.', { lit: ['centres'] }),
      p('output', 'Output', 'For each dot it names the nearest centre. All dots of one centre are a group. It cannot say what a group means. Somebody has to look and say: these are the ones who buy every weekend.', { lit: ['centres', 'output'], run: [['centres', 'output']] }),
      p('truth', 'No right answer', 'There is none, and so it is never told that it was wrong. With other starting places it may find other groups, and both can make sense.', { lit: ['input', 'output'] }),
      p('error', 'In place of the error', 'What it makes small is the distance: how far the dots are from their centre on average. If that is small, the groups are tight. With more centres it always gets smaller, so a small distance alone does not prove that the number was right.', { lit: ['output'] }),
      p('back', 'Nothing goes back', 'There is no backpropagation. Two simple steps take turns. First every dot joins its nearest centre. Then every centre moves to the middle of its dots.', { lit: ['centres', 'output'], run: [['centres', 'output']], back: [['output', 'centres']] }),
      p('rate', 'No learning rate', 'A centre goes to the middle of its dots in one move, so there is no rate to set. What you choose is the number of centres, and where they begin.', { lit: ['centres'] }),
      p('round', 'One round', 'Join, then move: two steps make one round. It ends by itself when no dot changes its group any more, mostly after a few rounds. Watch the centres walk.', { run: [['input', 'centres'], ['centres', 'output']] }),
    ],
  },
  // ---- pictures
  digits: {
    parts: {
      input: { x: 11, y: 25, kind: 'pixels', w: 61, label: '64 dots' }, filters: { x: 34, y: 25, kind: 'column', n: 6, tone: 'teal', label: '6 filters' }, output: { x: 60, y: 25, kind: 'bars', bars: [['1', 0.12], ['7', 0.8, true], ['9', 0.08]], label: 'ten chances' },
      truth: { x: 88, y: 39, text: '7', tone: 'green', label: 'right answer', under: true, size: 16 }, error: { x: 88, y: 12, text: '1 - 0.80\n= 0.20', tone: 'red', label: 'error' },
    },
    wires: [['input', 'filters'], ['filters', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This network reads handwritten digits. It is a convolutional network: small filters slide over the picture and look for strokes. After them, one neuron for each digit adds up what was found.', { lit: ['input', 'filters', 'output'] }),
      p('input', 'Input', 'The picture is 8 dots wide and 8 dots high, so 64 numbers go in. Each says how much ink is there, from 0 for paper to 1 for black. The network does not see a seven. It sees 64 numbers.', { lit: ['input'] }),
      p('learned', 'Filters and weights', 'Each of the six filters has 9 weights, for a window of 3 by 3 dots. The same filter is used at every place. After it come the weights from what was found to the ten digits. That makes 610 numbers to learn.', { lit: ['input', 'filters'], run: [['input', 'filters']] }),
      p('output', 'Output', 'Ten chances come out, one for each digit, and together they make 100 percent. Here the 7 has 80 percent. The digit with the highest chance is the answer.', { lit: ['filters', 'output'], run: [['input', 'filters'], ['filters', 'output']] }),
      p('truth', 'Right answer', 'Each training picture carries a label, the digit that the writer meant. The right output would be 1 for this digit and 0 for the nine others.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'The 7 got 0.80 and should have got 1. So 0.20 is missing there, and it went to the wrong digits. The loss is small when the right digit got nearly everything, and very large when it got almost nothing.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'Backpropagation', 'The error goes back from the digits to the filters. A filter that spoke for a wrong digit is weakened there. Because a filter is used at many places, it gets the blame of all these places together.', { lit: ['error', 'output', 'filters', 'input'], back: [['error', 'output'], ['output', 'filters'], ['filters', 'input']] }),
      p('rate', 'Learning rate', 'It says how far each of the 610 numbers moves against its blame. If it is too high, the accuracy jumps up and down or falls to guessing. If it is too low, hours would pass.', { lit: ['filters', 'output'] }),
      p('round', 'One round', 'One correction looks at a handful of pictures, a batch. When all training pictures were used once, an epoch is over. Watch the accuracy grow, and look at the filters in the tab Inside.', { run: [['input', 'filters'], ['filters', 'output'], ['output', 'error']] }),
    ],
  },
  squeeze: {
    parts: {
      input: { x: 11, y: 25, kind: 'pixels', w: 58, label: 'picture' }, coder: { x: 30, y: 25, kind: 'column', n: 5, tone: 'teal', label: 'squeeze' }, code: { x: 47, y: 25, text: '0.6\n-0.3', tone: 'purple', label: 'code' }, maker: { x: 64, y: 25, kind: 'column', n: 5, tone: 'orange', label: 'rebuild' },
      output: { x: 85, y: 16, kind: 'pixels', w: 54, pale: true, label: 'copy' }, error: { x: 85, y: 41, text: 'copy -\npicture', tone: 'red', label: 'error', size: 12 },
    },
    wires: [['input', 'coder'], ['coder', 'code'], ['code', 'maker'], ['maker', 'output'], ['output', 'error']],
    pages: [
      p('model', 'The model', 'An autoencoder copies pictures through a narrow gap. Its first half squeezes a picture into a few numbers. Its second half draws the picture again from only these numbers.', { lit: ['input', 'coder', 'code', 'maker', 'output'] }),
      p('input', 'Input', 'A picture of a digit goes in, as 64 numbers for its 64 dots. To begin with, there are only the digits 0, 1 and 2.', { lit: ['input'] }),
      p('learned', 'What it learns', 'Both halves have weights, 4,354 numbers in all. The gap in the middle, the code, has only two numbers. So the weights have to find out what matters most about a digit.', { lit: ['coder', 'code', 'maker'], run: [['coder', 'code'], ['code', 'maker']] }),
      p('output', 'Output', 'Out come 64 numbers again: the copy. It is a little blurry, because everything had to pass through the gap. The code is useful as well. Two numbers can be drawn as a place on a map.', { lit: ['code', 'maker', 'output'], run: [['code', 'maker'], ['maker', 'output']] }),
      p('truth', 'The right answer', 'It is the picture that went in. Nobody has to write a label, because the task checks itself. This is called self-supervised learning.', { lit: ['input', 'output'] }),
      p('error', 'Error', 'For each of the 64 dots: ink in the copy minus ink in the picture. If a dot is 0.7 and should be 1, the error is -0.3. The loss puts all 64 into one number.', { lit: ['input', 'output', 'error'], run: [['output', 'error']] }),
      p('back', 'Backpropagation', 'The error goes back through the second half, through the gap, and through the first half. So the first half learns to write a better code, although nobody ever told it what a good code is.', { lit: ['error', 'output', 'maker', 'code', 'coder', 'input'], back: [['error', 'output'], ['output', 'maker'], ['maker', 'code'], ['code', 'coder']] }),
      p('rate', 'Learning rate', 'Each weight moves against its blame, here by a rate of 0.01. With five layers one has to be more careful than with a single neuron: too much, and all copies turn into the same grey spot.', { lit: ['coder', 'code', 'maker'] }),
      p('round', 'One round', 'One correction copies 16 pictures and moves all the weights once. Watch how the copies get clearer, and how the digits part from each other on the map.', { run: [['input', 'coder'], ['coder', 'code'], ['code', 'maker'], ['maker', 'output']] }),
    ],
  },
  // ---- language
  letters: {
    parts: {
      input: { x: 11, y: 36, text: 'm', label: 'letter', size: 18, under: true }, memory: { x: 36, y: 36, text: '24 numbers', tone: 'purple', label: 'memory', under: true }, before: { x: 36, y: 11, text: 'the letters\nbefore', label: '' }, output: { x: 65, y: 30, kind: 'bars', bars: [['i', 0.7, true], ['a', 0.2], ['z', 0.03]], label: '27 chances' },
      truth: { x: 89, y: 40, text: 'i', tone: 'green', label: 'real letter', under: true, size: 18 }, error: { x: 88, y: 12, text: '1 - 0.70\n= 0.30', tone: 'red', label: 'error' },
    },
    wires: [['input', 'memory'], ['before', 'memory'], ['memory', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This network reads a word letter by letter and guesses the next letter. It is a recurrent network: after each letter it carries a memory on to the next one.', { lit: ['input', 'before', 'memory', 'output'] }),
      p('input', 'Input', 'Two things go in at each step: one letter, and the memory of the letters before it. A letter is a row of 27 numbers, with a single 1 at its place. The 27th sign is a dot, for the start and the end of a word.', { lit: ['input', 'before', 'memory'], run: [['input', 'memory'], ['before', 'memory']] }),
      p('learned', 'Weights and memory', 'Weights lead from the letter to the memory, from the old memory to the new one, and from the memory to the answer. That makes 1,923 numbers. The same weights are used for every letter of the word.', { lit: ['input', 'before', 'memory', 'output'] }),
      p('output', 'Output', 'Out come 27 chances, one for each possible next sign. After "m" the letter i may get 70 percent. Draw from these chances again and again, and a new word is written.', { lit: ['memory', 'output'], run: [['memory', 'output']] }),
      p('truth', 'Right answer', 'It is the letter that really comes next in the word. The word "mill" gives five little tasks: m, i, l, l, and then the end. No labels are needed.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'The real letter got a chance of 0.70 and should have got 1. The loss grows with the surprise: the smaller the chance of the real letter, the larger the loss.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'Back through time', 'The error goes back from the answer to the memory, and from there letter by letter to the start of the word. So the weights learn which early letters should have been remembered. This is called backpropagation through time.', { lit: ['error', 'output', 'memory', 'before', 'input'], back: [['error', 'output'], ['output', 'memory'], ['memory', 'before'], ['memory', 'input']] }),
      p('rate', 'Learning rate', 'It is 0.01 here. On the long way back, blame can grow huge. So it is cut off at a limit before the weights move by it.', { lit: ['memory', 'before', 'output'] }),
      p('round', 'One round', 'One correction reads 8 words and moves all the weights once. Watch the words that it invents: at first they are noise, and later they sound like villages.', { run: [['input', 'memory'], ['memory', 'output'], ['output', 'error']] }),
    ],
  },
  meanings: {
    parts: {
      input: { x: 12, y: 13, text: 'cat', tone: 'orange', label: 'word' }, place: { x: 40, y: 25, kind: 'dots', dots: [[-0.55, 0.5, 1], [-0.4, 0.6, 1], [-0.65, 0.35, 1], [0.6, 0.4, 0], [0.5, 0.6, 0], [0.1, -0.6, 3], [0.25, -0.5, 3]], label: 'places on a map', w: 88 }, output: { x: 72, y: 25, kind: 'bars', bars: [['sleeps', 0.6, true], ['hay', 0.45], ['road', 0.05]], label: 'chances' },
      truth: { x: 12, y: 39, kind: 'words', words: ['the', 'cat', 'sleeps'], mark: [1], label: 'sentence', w: 82, under: true }, error: { x: 92, y: 40, text: 'too low', tone: 'red', label: 'error', under: true, size: 12 },
    },
    wires: [['input', 'place'], ['place', 'output'], ['output', 'error']],
    pages: [
      p('model', 'The model', 'This model gives every word a place on a map. It is never told what a word means. It only has to answer one question: which words stand near this one?', { lit: ['input', 'place', 'output'] }),
      p('input', 'Input', 'One word goes in, taken from the middle of a sentence. Here it is "cat". The model knows 50 words in all.', { lit: ['input', 'truth'] }),
      p('learned', 'What it learns', 'The places themselves are the weights. Each word has two numbers for its place, which one calls its embedding, and two more for how it pulls its neighbours. Large models have hundreds of numbers for a word.', { lit: ['place'] }),
      p('output', 'Output', 'For each of the 50 words it gives a chance that this word stands nearby. Near "cat" one expects "sleeps" and "hay", but not "road".', { lit: ['place', 'output'], run: [['input', 'place'], ['place', 'output']] }),
      p('truth', 'Right answer', 'It comes from the text itself: the words that really stood around "cat" in this sentence, up to three words away. Nobody has to explain a word.', { lit: ['truth', 'output'] }),
      p('error', 'Error', 'If "sleeps" stood there and got only a small chance, the error is large. Its chance should go up, and the chances of all the other words down.', { lit: ['truth', 'output', 'error'], run: [['output', 'error']] }),
      p('back', 'How the error goes back', 'The error moves the places. The word "cat" is pulled a little towards the words that it met. "Dog" meets the same words, so it is pulled the same way. That is how alike words come to lie together.', { lit: ['error', 'output', 'place'], back: [['error', 'output'], ['output', 'place']] }),
      p('rate', 'Learning rate', 'It says how far a word moves on the map in each correction, here 0.03. Too much, and words fly past their place. Too little, and they stay in the heap in which they began.', { lit: ['place'] }),
      p('round', 'One round', 'One correction takes twelve words from the sentences and moves them once. Watch the map: animals, vehicles, food and people find each other, although nobody named these groups.', { run: [['input', 'place'], ['place', 'output'], ['output', 'error']] }),
    ],
  },
  mood: {
    parts: {
      input: { x: 14, y: 25, kind: 'words', words: ['the', 'film', 'was', 'great'], mark: [3], label: 'sentence', w: 88 }, weights: { x: 45, y: 25, text: 'great +1.4\nfilm -0.1', tone: 'purple', size: 12, label: 'word weights' }, output: { x: 69, y: 25, kind: 'round', text: '0.8', label: 'happy?' },
      truth: { x: 89, y: 39, text: 'happy = 1', tone: 'green', label: 'right answer', under: true }, error: { x: 89, y: 12, text: '0.8 - 1\n= -0.2', tone: 'red', label: 'error' },
    },
    wires: [['input', 'weights'], ['weights', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This model says whether a sentence is happy or sad. It is a single neuron with very many inputs, one for each word that it knows.', { lit: ['input', 'weights', 'output'] }),
      p('input', 'Input', 'A sentence goes in, cut into its words. For each word the input is 1 if it is there and 0 if not. The order of the words is lost, as if they were shaken in a bag.', { lit: ['input'] }),
      p('learned', 'Weights and bias', 'Each word has one weight. Words such as "great" get a weight above zero, words such as "awful" one below it, and words such as "the" stay near zero. A bias is added at the end.', { lit: ['input', 'weights'], run: [['input', 'weights']] }),
      p('output', 'Output', 'All weights of the words in the sentence are added up, and the sum is squeezed to between 0 and 1. Near 1 means happy, near 0 means sad. Here it says 0.8, so it is fairly sure: happy.', { lit: ['weights', 'output'], run: [['weights', 'output']] }),
      p('truth', 'Right answer', 'Every training sentence is marked as happy, which counts as 1, or sad, which counts as 0. There are 200 of them to learn from.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'Error = output - right answer. Here that is 0.8 - 1 = -0.2. The answer was right, but it could have been surer, so even here there is something to learn.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'How the error goes back', 'The error goes straight to the words of this sentence, and each gets the same share. "Great" stands mostly in happy sentences, so its shares add up. "The" stands in both kinds, and its shares cancel out.', { lit: ['error', 'output', 'weights', 'input'], back: [['error', 'output'], ['output', 'weights']] }),
      p('rate', 'Learning rate', 'It is 1 here, far more than in the other lessons. A single layer with inputs of only 0 and 1 can bear such large steps.', { lit: ['weights', 'output'] }),
      p('round', 'One round', 'One correction reads 8 sentences and moves the weights of their words. Watch the coloured words, and then try a sentence with "not". That is where this model fails.', { run: [['input', 'weights'], ['weights', 'output'], ['output', 'error']] }),
    ],
  },
  attention: {
    parts: {
      query: { x: 13, y: 13, text: 'Ben?', tone: 'orange', label: 'question' }, items: { x: 40, y: 37, kind: 'words', words: ['Ann:3', 'Ben:7', 'Cem:1'], label: 'what it is given', w: 156, under: true }, shares: { x: 46, y: 12, kind: 'bars', bars: [['Ann', 0.05], ['Ben', 0.9, true], ['Cem', 0.05]], label: 'attention' },
      output: { x: 69, y: 25, text: '7', tone: 'blue', label: 'answer', size: 18 }, truth: { x: 91, y: 39, text: '7', tone: 'green', label: 'right', under: true, size: 18 }, error: { x: 91, y: 12, text: '1 - 0.9\n= 0.1', tone: 'red', label: 'error' },
    },
    wires: [['query', 'shares'], ['items', 'shares'], ['shares', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This model learns where to look. It gets some items and a question, and decides how much attention each item deserves. The same idea is at the heart of every large chatbot.', { lit: ['query', 'items', 'shares', 'output'] }),
      p('input', 'Input', 'Five people go in, each with a number, and then a name is asked. The answer stands in the input. The model only has to look at the right place.', { lit: ['query', 'items'] }),
      p('learned', 'Queries and keys', 'Each name has a query, which says what it is looking for, and a key, which says what it has to offer. Both are lists of four numbers. These lists are the weights: 64 numbers for eight names.', { lit: ['query', 'items', 'shares'], run: [['query', 'shares'], ['items', 'shares']], together: true }),
      p('output', 'Output', 'Query times key gives a score for every item. The softmax turns the scores into shares that add up to one. The answer is read from the items in these shares.', { lit: ['shares', 'output'], run: [['shares', 'output']] }),
      p('truth', 'Right answer', 'It is the number of the person who was asked for. The model is told only this number. Nobody tells it whom it should have looked at.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'The right number got a share of 0.9 and should have got 1, so 0.1 went to the wrong people. The smaller the share of the right number, the larger the loss.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'Backpropagation', 'The error goes back through the shares to the queries and keys. The query of "Ben" and the key of "Ben" are pulled towards each other. Pairs that do not belong together are pushed apart.', { lit: ['error', 'output', 'shares', 'query', 'items'], back: [['error', 'output'], ['output', 'shares'], ['shares', 'query'], ['shares', 'items']] }),
      p('rate', 'Learning rate', 'It is 0.01 here. If it is too high, the attention jumps from one item to another and never settles.', { lit: ['query', 'items', 'shares'] }),
      p('round', 'One round', 'One correction goes through 8 new examples, picked at random, and moves all queries and keys once. Watch the shares: at first they are spread evenly, and then they gather on the right person.', { run: [['query', 'shares'], ['items', 'shares'], ['shares', 'output'], ['output', 'error']] }),
    ],
  },
  // ---- learning by doing
  maze: {
    parts: {
      input: { x: 15, y: 25, kind: 'grid', rows: ['S.#....', '..#....', '.......', '..#....', '..#...G', '..#....', '..#....'], label: 'where it stands' }, table: { x: 44, y: 25, kind: 'bars', bars: [['up', 0.1], ['right', 0.8, true], ['down', 0.3], ['left', 0.05]], label: '4 guesses' }, output: { x: 68, y: 27, text: 'right', tone: 'blue', label: 'move' },
      reward: { x: 90, y: 39, text: '+1 at goal\n-0.01 a step', tone: 'green', label: 'reward', under: true, size: 12 }, error: { x: 89, y: 12, text: 'better or\nworse?', tone: 'red', label: 'surprise', size: 12 },
    },
    wires: [['input', 'table'], ['table', 'output'], ['output', 'reward'], ['reward', 'error']],
    pages: [
      p('model', 'The model', 'This learner finds its way by trying. It is not a network. It keeps a table: for every square it writes down how good each of the four directions is. The method is called Q-learning.', { lit: ['input', 'table', 'output'] }),
      p('input', 'Input', 'What it is told is only the square on which it stands. It does not see the walls, the pits or the goal. It has to run into them.', { lit: ['input'] }),
      p('learned', 'What it learns', 'The table: four guesses for each of the 64 squares, 256 numbers. Each guess says how much reward will still come if it goes that way from here. At first they are all zero.', { lit: ['input', 'table'], run: [['input', 'table']] }),
      p('output', 'Output', 'It takes the direction with the highest guess. Now and then, here one time in ten, it takes any direction, just to see what happens. This is its curiosity.', { lit: ['table', 'output'], run: [['table', 'output']] }),
      p('truth', 'Reward, not answer', 'Nobody tells it the right move. It gets +1 at the goal, -1 in a pit, and -0.01 for every step, so that short ways are better. Everything else it has to work out from that.', { lit: ['output', 'reward'], run: [['output', 'reward']] }),
      p('error', 'In place of the error', 'After each move it compares two things: what it had expected, and what it got plus what the next square promises. The difference is the surprise. It plays the part of the error.', { lit: ['reward', 'error', 'table'], run: [['reward', 'error']] }),
      p('back', 'How the news goes back', 'There is no backpropagation. The surprise corrects the guess for the square it came from, and no other. In the next attempt, the square before learns from that one. So the news of the goal walks back step by step.', { lit: ['error', 'table', 'input'], back: [['error', 'table'], ['table', 'input']] }),
      p('rate', 'Learning rate', 'It says how much of the surprise is believed, here one half. With 1 it believes only the latest try. On a slippery floor that is a bad idea, because one slip would wipe out what it knew.', { lit: ['table', 'error'] }),
      p('round', 'One round', 'One attempt goes from the start to the goal, into a pit, or until 200 moves are over. After every single move one guess is corrected. Watch the arrows and colours grow back from the goal.', { run: [['input', 'table'], ['table', 'output'], ['output', 'reward'], ['reward', 'error']] }),
    ],
  },
  river: {
    parts: {
      input: { x: 13, y: 25, text: 'all on\nthe left', label: 'who is where', size: 12 }, book: { x: 41, y: 25, kind: 'bars', bar: 26, bars: [['alone', 0.2], ['wolf', 0.1], ['goat', 0.9, true], ['cabbage', 0.15]], label: 'page' }, output: { x: 67, y: 27, text: 'take\ngoat', tone: 'blue', label: 'move', size: 12 },
      reward: { x: 90, y: 39, text: '-1 for\neach trip', tone: 'green', label: 'cost', under: true, size: 12 }, error: { x: 89, y: 12, text: 'shorter\ntrip?', tone: 'red', label: 'surprise', size: 12 },
    },
    wires: [['input', 'book'], ['book', 'output'], ['output', 'reward'], ['reward', 'error']],
    pages: [
      p('model', 'The model', 'Two learners work together here. A notebook has a page for every position it met. A small network studies this notebook and learns to play from it.', { lit: ['input', 'book', 'output'] }),
      p('input', 'Input', 'What goes in is the position: for the farmer, the wolf, the goat and the cabbage, on which bank each of them is. That is four numbers, 0 or 1, and only a few positions are allowed.', { lit: ['input'] }),
      p('learned', 'What it learns', 'The notebook learns, for every position and every choice, how many trips are still needed. The network learns weights that lead from a position to the best choice.', { lit: ['input', 'book'], run: [['input', 'book']] }),
      p('output', 'Output', 'The answer is the next trip: go alone, or take the wolf, the goat or the cabbage. It takes the choice that promises the fewest trips, and sometimes any choice, out of curiosity.', { lit: ['book', 'output'], run: [['book', 'output']] }),
      p('truth', 'Cost, not answer', 'Nobody shows it the solution. Each trip costs one, and a trip after which somebody would be eaten is refused. It is finished when all four are on the other side.', { lit: ['output', 'reward'], run: [['output', 'reward']] }),
      p('error', 'Error', 'The notebook looks at its surprise: did it take more trips than its page said? The network has a real error: how far its choice was from the best choice in the notebook.', { lit: ['reward', 'error', 'book'], run: [['reward', 'error']] }),
      p('back', 'How the error goes back', 'In the notebook, one page is corrected after each trip, and the news walks back from the end to the start. In the network, the error runs back through its weights: backpropagation.', { lit: ['error', 'book', 'input'], back: [['error', 'book'], ['book', 'input']] }),
      p('rate', 'Learning rate', 'It belongs to the network, and says how far its weights move in each correction. The notebook needs none, because the same trip always has the same result, so it can believe each try fully.', { lit: ['book', 'error'] }),
      p('round', 'One round', 'First it practises and fills the notebook, then the network studies it, and then it tries the puzzle. Watch how the attempts get shorter, down to seven trips.', { run: [['input', 'book'], ['book', 'output'], ['output', 'reward'], ['reward', 'error']] }),
    ],
  },
  hanoi: {
    parts: {
      input: { x: 11, y: 25, kind: 'picture', name: 'tower3', w: 68, label: 'tower' }, reader: { x: 42, y: 25, text: 'reads,\n16 notes', tone: 'purple', label: 'network', size: 12 }, output: { x: 68, y: 25, text: 'move\n1 to 3', tone: 'blue', label: 'answer', size: 12 },
      truth: { x: 90, y: 39, text: 'notebook', tone: 'green', label: 'teacher', under: true }, error: { x: 90, y: 12, text: 'other\nmove?', tone: 'red', label: 'error', size: 12 },
    },
    wires: [['input', 'reader'], ['reader', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'Two learners work together. A notebook finds out by trying how good each move is. A recurrent network studies the notebook, and looks for the rule behind it, so that it can also solve larger towers.', { lit: ['input', 'reader', 'output'] }),
      p('input', 'Input', 'The position goes in as a list: for each disc, from the largest to the smallest, the peg on which it lies. The network reads this list one disc at a time.', { lit: ['input', 'reader'], run: [['input', 'reader']] }),
      p('learned', 'What it learns', 'After each disc the network swaps one short note for another, out of 16. Its weights say which note follows which, and which move belongs to the last note. The same weights serve every disc, so any height will do.', { lit: ['reader'] }),
      p('output', 'Output', 'Out comes the next move: from which peg to which peg. It is a chance for every possible move, and the highest one is played.', { lit: ['reader', 'output'], run: [['reader', 'output']] }),
      p('truth', 'Who is the teacher?', 'No person shows the solution. The notebook is the teacher. It learned by trying: each move costs one, and fewer moves are better. For each position it knows the best move, once it has practised enough.', { lit: ['truth', 'output'] }),
      p('error', 'Error', 'The error compares the chances of the network with the best move in the notebook. If the right move got little, the error is large.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'Backpropagation', 'The error goes back from the move to the last note, and from there disc by disc to the first. So each step learns whether it passed on the right note. In the lesson the blame is drawn in orange.', { lit: ['error', 'output', 'reader', 'input'], back: [['error', 'output'], ['output', 'reader'], ['reader', 'input']] }),
      p('rate', 'Learning rate', 'It says how far the weights move in each correction. If it is too large, a rule that was nearly found falls apart again.', { lit: ['reader', 'output'] }),
      p('round', 'One round', 'Practise, study, try: that is one round. The towers grow from small to large. Watch whether it can solve a tower that it never practised. Only then has it found the rule.', { run: [['input', 'reader'], ['reader', 'output'], ['output', 'error']] }),
    ],
  },
  chess: {
    parts: {
      input: { x: 13, y: 25, kind: 'grid', rows: ['#.#.#.', '.#x#.#', '#.#.#.', '.#.#.#', '#.S.#.', '.#.#.#'], label: 'position' }, worth: { x: 40, y: 25, kind: 'bars', bars: [['pawn', 0.15], ['knight', 0.4], ['rook', 0.6], ['queen', 1]], label: 'worth of pieces' }, output: { x: 67, y: 29, text: '62%\nto win', tone: 'blue', label: 'output' },
      truth: { x: 90, y: 39, text: 'won = 1', tone: 'green', label: 'end of the game', under: true }, error: { x: 90, y: 12, text: '0.62 - 1\n= -0.38', tone: 'red', label: 'error' },
    },
    wires: [['input', 'worth'], ['worth', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This player knows the rules of chess and nothing else. It learns how much each piece is worth, by playing against itself. Before a move it tries all moves, and takes the one after which it stands best.', { lit: ['input', 'worth', 'output'] }),
      p('input', 'Input', 'A position on the board goes in. For the model it is a count: how many pawns, knights, bishops, rooks and queens each side has.', { lit: ['input'] }),
      p('learned', 'What it learns', 'Five weights: the worth of a pawn, a knight, a bishop, a rook and a queen. All begin at zero, so at first a queen is worth no more than a pawn, and it plays without any plan.', { lit: ['input', 'worth'], run: [['input', 'worth']] }),
      p('output', 'Output', 'It adds up its own pieces and takes away those of the other side. The sum is squeezed to between 0 and 1. That is the chance to win from this position.', { lit: ['worth', 'output'], run: [['worth', 'output']] }),
      p('truth', 'Right answer', 'The end of the game tells it: 1 for a win, 0 for a loss, and one half for a draw. This answer comes late, and it is the same for all positions of that game.', { lit: ['output', 'truth'] }),
      p('error', 'Error', 'Error = output - result. It said 0.62, and the game was won, so 0.62 - 1 = -0.38: it thought too little of this position.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'How the error goes back', 'Each piece on the board gets its share of the blame. Were you a rook ahead, and you won? Then a rook is worth a little more. After many games the queen stands above the rook, and the rook above the pawn.', { lit: ['error', 'output', 'worth'], back: [['error', 'output'], ['output', 'worth']] }),
      p('rate', 'Learning rate', 'It is only 0.003 here, because a single game says little. A bad game can be won by luck. Many small steps let the luck cancel out.', { lit: ['worth', 'output'] }),
      p('round', 'One round', 'One round is a game against itself, and then 400 looks at positions from the last games. Every fifth game is an exam against a player who moves at random. Watch the worth of the pieces grow.', { run: [['input', 'worth'], ['worth', 'output'], ['output', 'error']] }),
    ],
  },
  // ---- making new things
  gan: {
    parts: {
      noise: { x: 10, y: 13, text: '0.3\n-0.8', label: 'noise' }, forger: { x: 32, y: 13, kind: 'picture', name: 'forger', w: 58, label: 'forger' }, fake: { x: 54, y: 13, kind: 'round', text: 'fake', tone: 'orange' }, real: { x: 54, y: 39, kind: 'round', text: 'real', tone: 'blue' },
      detective: { x: 73, y: 26, kind: 'picture', name: 'detective', w: 61, label: 'detective' }, output: { x: 92, y: 26, text: '0.2\nreal?', tone: 'purple', label: 'output', size: 12 },
    },
    wires: [['noise', 'forger'], ['forger', 'fake'], ['fake', 'detective'], ['real', 'detective'], ['detective', 'output']],
    pages: [
      p('model', 'The model', 'Here are two networks that play against each other. The forger makes fake dots. The detective says whether a dot is real or fake. Together they are called a GAN.'),
      p('input', 'Input', 'The forger gets two random numbers, which one calls noise. The detective gets a dot, sometimes a real one and sometimes a fake, and is not told which.', { lit: ['noise', 'forger', 'fake', 'real', 'detective'], run: [['noise', 'forger'], ['fake', 'detective'], ['real', 'detective']] }),
      p('learned', 'Weights and biases', 'Each of the two has weights and biases of its own, about 700 numbers each. When one of them learns, the numbers of the other stay as they are.', { lit: ['forger', 'detective'] }),
      p('output', 'Output', 'The output of the forger is a dot, made out of the noise. The output of the detective is a number between 0 and 1: how sure it is that the dot is real.', { lit: ['forger', 'fake', 'detective', 'output'], run: [['forger', 'fake'], ['fake', 'detective'], ['detective', 'output']] }),
      p('truth', 'Right answer', 'The detective knows it afterwards: real dots count as 1 and fakes as 0. The forger has no right answer. It only wants the detective to say 1 about its fakes.', { lit: ['fake', 'real', 'detective', 'output'] }),
      p('error', 'Two errors', 'Each has an error of its own. The detective said 0.2 about a fake, which should be 0: a small error. For the forger the same 0.2 should be 1: a large error. What is good for one is bad for the other.', { lit: ['output', 'forger', 'detective'] }),
      p('back', 'Backpropagation', 'The error of the forger goes back through the detective, whose weights stay fixed, and on into the forger. So the forger learns which way to push its dot to look more real, although it never sees a real one.', { lit: ['output', 'detective', 'fake', 'forger'], back: [['output', 'detective'], ['detective', 'fake'], ['fake', 'forger']] }),
      p('rate', 'Learning rate', 'Both use 0.003. It matters more than usual here. If one of them learns much faster, the other cannot follow, and the training falls apart.', { lit: ['forger', 'detective'] }),
      p('round', 'One round', 'First the detective learns from 32 real dots and 32 fakes. Then the forger learns from what the detective says about 32 new fakes. Watch the orange dots move to where the blue ones are.', { run: [['noise', 'forger'], ['forger', 'fake'], ['fake', 'detective'], ['detective', 'output']] }),
    ],
  },
  diffusion: {
    parts: {
      real: { x: 11, y: 10, text: 'real dot', tone: 'blue', label: '' }, noise: { x: 11, y: 40, text: '+ noise', tone: 'grey', label: '' }, input: { x: 34, y: 25, text: 'noisy dot\nand turn', label: 'input', size: 12 }, net: { x: 56, y: 25, kind: 'column', n: 5, tone: 'teal', label: 'network' }, output: { x: 75, y: 25, text: 'guessed\nnoise', tone: 'purple', label: 'output', size: 12 },
      error: { x: 91, y: 40, text: 'guess -\nnoise', tone: 'red', label: 'error', under: true, size: 12 },
    },
    wires: [['real', 'input'], ['noise', 'input'], ['input', 'net'], ['net', 'output'], ['output', 'error']],
    pages: [
      p('model', 'The model', 'This network learns to take noise away. When it can do that, it is given nothing but noise, and takes away more and more of it, until a shape is left. Picture makers work in this way.', { lit: ['input', 'net', 'output'] }),
      p('input', 'Input', 'A real dot, spoiled with some noise, goes in. With it goes the turn: how much noise was added. The network does not know where the dot was before.', { lit: ['real', 'noise', 'input'], run: [['real', 'input'], ['noise', 'input']], together: true }),
      p('learned', 'Weights and biases', 'Two hidden layers with 32 units each have 1,346 weights and biases. One and the same network is used for every turn, from pure noise to the finished dot.', { lit: ['input', 'net', 'output'], run: [['input', 'net']] }),
      p('output', 'Output', 'Two numbers come out: the noise that it thinks is in this dot, to the side and upwards. Take the noise away, and you have a guess of the real dot.', { lit: ['net', 'output'], run: [['net', 'output']] }),
      p('truth', 'Right answer', 'It is the noise that we mixed in ourselves. So the right answer is always known, and nobody has to write labels.', { lit: ['noise', 'output'] }),
      p('error', 'Error', 'Error = guessed noise - real noise, for each of the two numbers. If it guessed 0.5 and it was 0.8, the error is -0.3. The loss is the average of the squared errors.', { lit: ['noise', 'output', 'error'], run: [['output', 'error']] }),
      p('back', 'Backpropagation', 'The error goes back through both hidden layers, and each weight gets its share of the blame. It is the same way back as in every network. Only the task is new.', { lit: ['error', 'output', 'net', 'input'], back: [['error', 'output'], ['output', 'net'], ['net', 'input']] }),
      p('rate', 'Learning rate', 'It is 0.003. This training is good-natured: one network with one clear task. Even ten times as much still works.', { lit: ['net'] }),
      p('round', 'One round', 'One correction takes 64 dots, each with its own amount of noise. In the picture you see the other direction: dots that begin as noise and are cleaned in ten turns. Watch the heart appear.', { run: [['input', 'net'], ['net', 'output'], ['output', 'error']] }),
    ],
  },
  // ---- chatbots
  tokens: {
    parts: {
      input: { x: 15, y: 25, kind: 'words', words: ['w', 'a', 'l', 'k', 'i', 'n', 'g'], label: 'letters', w: 75 }, count: { x: 45, y: 25, kind: 'bars', bars: [['i n', 0.9, true], ['t h', 0.7], ['w a', 0.3]], label: 'pairs, counted' }, output: { x: 80, y: 13, kind: 'words', words: ['walk', 'ing'], label: 'pieces', w: 88, tone: 'blue' }, list: { x: 80, y: 38, text: 'in, ing, the', tone: 'purple', label: 'list of joins', under: true, size: 12 },
    },
    wires: [['input', 'count'], ['count', 'list'], ['list', 'output']],
    pages: [
      p('model', 'The model', 'This one cuts text into pieces, the tokens. It comes before a chatbot, which reads tokens and not letters. It is not a network. It only counts and joins.'),
      p('input', 'Input', 'A text goes in, at first cut into single letters. A small mark shows where a new word begins.', { lit: ['input'] }),
      p('learned', 'What it learns', 'It learns a list of joins, in their order. For example: i and n become "in", then in and g become "ing". That list is all there is. There are no weights.', { lit: ['count', 'list'], run: [['count', 'list']] }),
      p('output', 'Output', 'Any text, cut into pieces that are on the list. Common words become one piece, rare words several. "Walking" may become "walk" and "ing".', { lit: ['list', 'output'], run: [['list', 'output']] }),
      p('truth', 'No right answer', 'Nobody says how a word should be cut. The pieces follow from what is common in the text. That is why a list made from English cuts Spanish into many small bits.', { lit: ['input', 'output'] }),
      p('error', 'In place of the error', 'What counts is how many pieces a word needs on average. Fewer pieces mean less work for the model that reads them. But the longer the list, the more pieces that model has to know.', { lit: ['output', 'list'] }),
      p('back', 'Nothing goes back', 'There is no error and no backpropagation. Each step only counts again, because after a join there are new neighbours.', { lit: ['input', 'count'], run: [['input', 'count']] }),
      p('rate', 'In place of the rate', 'You set how many joins it may make. A chatbot has a list of many ten thousand pieces. Here there are at most 100.', { lit: ['list'] }),
      p('round', 'One round', 'Count all pairs of neighbours, take the most common pair, and join it everywhere: that is one step. Watch how the first joins are letters, and later whole words appear.', { run: [['input', 'count'], ['count', 'list'], ['list', 'output']] }),
    ],
  },
  nextword: {
    parts: {
      input: { x: 15, y: 25, kind: 'words', words: ['of', 'france', 'is'], label: 'last 3 words', w: 88 }, hidden: { x: 39, y: 25, kind: 'column', n: 6, tone: 'teal', label: '24 units' }, output: { x: 62, y: 30, kind: 'bars', bars: [['paris', 0.75, true], ['rome', 0.15], ['hay', 0.02]], label: '53 chances' },
      truth: { x: 90, y: 39, text: 'paris', tone: 'green', label: 'real word', under: true }, error: { x: 90, y: 12, text: '1 - 0.75\n= 0.25', tone: 'red', label: 'error' },
    },
    wires: [['input', 'hidden'], ['hidden', 'output'], ['output', 'error'], ['truth', 'error']],
    pages: [
      p('model', 'The model', 'This is a tiny language model. It sees the last words of a sentence and guesses the next one. Large chatbots do the same, only with far more words and weights.', { lit: ['input', 'hidden', 'output'] }),
      p('input', 'Input', 'The last three words go in. Each word is a row of 53 numbers, with a single 1 at its place, because the model knows 53 words. How far it can look back is called its context.', { lit: ['input'] }),
      p('learned', 'Weights and biases', 'One hidden layer of 24 units lies between the words and the answer. That makes 5,165 weights and biases. All that it knows, such as the capital of France, is spread over these numbers.', { lit: ['input', 'hidden', 'output'], run: [['input', 'hidden']] }),
      p('output', 'Output', 'Out come 53 chances, one for each word it knows, and together they make 100 percent. To write, it draws a word by these chances, adds it to the sentence, and begins again.', { lit: ['hidden', 'output'], run: [['input', 'hidden'], ['hidden', 'output']] }),
      p('truth', 'Right answer', 'It is the word that really comes next in the training text. So every sentence is full of little tasks with known answers, and nobody has to label anything.', { lit: ['output', 'truth'] }),
      p('error', 'Error', '"Paris" got 0.75 and should have got 1, so 0.25 is missing. The loss measures the surprise about the real word. If its chance was tiny, the loss is large.', { lit: ['output', 'truth', 'error'], run: [['output', 'error'], ['truth', 'error']], together: true }),
      p('back', 'Backpropagation', 'The error goes back from the words to the hidden units, and from there to the three words that went in. The link from "france" to "paris" gets stronger, and the one to "rome" weaker.', { lit: ['error', 'output', 'hidden', 'input'], back: [['error', 'output'], ['output', 'hidden'], ['hidden', 'input']] }),
      p('rate', 'Learning rate', 'It is 0.01 here. In large models it is often raised slowly at first and lowered towards the end, because one training costs a fortune and must not fail.', { lit: ['hidden', 'output'] }),
      p('round', 'One round', 'One correction reads 16 places in the text and moves all the weights once. Watch how its sentences turn from nonsense into sense, and how sure it is about lands that do not exist.', { run: [['input', 'hidden'], ['hidden', 'output'], ['output', 'error']] }),
    ],
  },
  rag: {
    parts: {
      input: { x: 13, y: 13, text: 'When does\nit open?', tone: 'orange', label: 'question', size: 12 }, notes: { x: 13, y: 38, text: '12 notes', label: 'library', under: true }, match: { x: 39, y: 25, kind: 'bars', bar: 26, bars: [['note 1', 0.9, true], ['note 2', 0.3], ['note 3', 0.05]], label: 'how alike' }, found: { x: 65, y: 25, text: 'notes\n1 and 2', tone: 'purple', label: 'fetched', size: 12 }, output: { x: 89, y: 25, text: 'at nine', tone: 'blue', label: 'answer' },
    },
    wires: [['input', 'match'], ['notes', 'match'], ['match', 'found'], ['found', 'output']],
    pages: [
      p('model', 'The model', 'This is not one model but a chain: first look things up, then answer from what was found. It is called retrieval-augmented generation, RAG for short. Nothing is trained in this lesson.'),
      p('input', 'Input', 'A question goes in, and a library of notes stands ready. Here there are 12 notes about a made-up village.', { lit: ['input', 'notes'] }),
      p('learned', 'What was learned before', 'The part that turns texts into lists of numbers was trained beforehand, as in "Word meanings". It knows that "bike" and "bicycle" are close. New notes can be added at any time, without any training.', { lit: ['input', 'notes', 'match'], run: [['input', 'match'], ['notes', 'match']], together: true }),
      p('output', 'Output', 'The closest notes are fetched, and the answer is made from them. So one can always look at the note from which the answer came.', { lit: ['match', 'found', 'output'], run: [['match', 'found'], ['found', 'output']] }),
      p('truth', 'Right answer', 'For testing, 12 questions were written with their right notes. Two of them have no answer in the library. There the right answer is: the notes do not say.', { lit: ['notes', 'output'] }),
      p('error', 'Two kinds of error', 'Either the right note was not found, or it was found and used wrongly. It helps to count the two separately, because each needs another repair.', { lit: ['match', 'found', 'output'] }),
      p('back', 'Nothing goes back', 'An error does not change any weights here. You repair the chain by hand: better notes, more notes fetched, or a rule that it may say "I do not know".', { lit: ['notes', 'found', 'output'] }),
      p('rate', 'In place of the rate', 'You set how many notes are fetched. Too few, and the right one may be missing. Too many, and the answer drowns in what does not matter.', { lit: ['match', 'found'] }),
      p('round', 'One round', 'One step is one question: compare, fetch, answer. Watch which notes it fetches, and what it says when there is no note about the question.', { run: [['input', 'match'], ['match', 'found'], ['found', 'output']] }),
    ],
  },
  agent: {
    parts: {
      input: { x: 14, y: 13, text: '3 apples and\n2 pears?', tone: 'orange', label: 'goal', size: 12 }, think: { x: 45, y: 13, text: 'What is\nmissing?', tone: 'purple', label: 'think', size: 12 }, act: { x: 76, y: 13, text: 'price list\ncalculator', tone: 'blue', label: 'act: use a tool', size: 12 }, look: { x: 60, y: 39, text: 'apple = 3', label: 'look, and note it', under: true }, output: { x: 18, y: 39, text: '17 coins', tone: 'green', label: 'answer', under: true },
    },
    wires: [['input', 'think'], ['think', 'act'], ['act', 'look'], ['look', 'think'], ['think', 'output']],
    pages: [
      p('model', 'The model', 'An agent works in a loop: it thinks, uses a tool, looks at the result, and thinks again. In real agents a language model does the thinking. Here a few simple rules do it. Nothing is trained.'),
      p('input', 'Input', 'A goal goes in, such as: what do 3 apples and 2 pears cost? With it come the tools that it may use: a price list and a calculator.', { lit: ['input', 'act'] }),
      p('learned', 'What it can and knows', 'It learns nothing for good. During one goal it keeps notes, here at most two. What does not fit any more is forgotten, and has to be looked up again.', { lit: ['look', 'think'], run: [['look', 'think']] }),
      p('output', 'Output', 'In each turn the output is an action: which tool to use, and with what. Only when nothing is missing any more is the output an answer.', { lit: ['think', 'act', 'output'], run: [['think', 'act']] }),
      p('truth', 'Right answer', 'For testing we know what each purchase costs. The agent does not. It has to find out with its tools.', { lit: ['output'] }),
      p('error', 'Error', 'An answer is right or wrong. It may also give up, because its turns are used up. Without a price list it makes prices up, and says them just as surely.', { lit: ['act', 'look', 'output'] }),
      p('back', 'What goes back', 'No error goes back into weights. What goes back is the result of each tool. It is the next input for thinking. This is the feedback loop of an agent.', { lit: ['act', 'look', 'think'], run: [['think', 'act'], ['act', 'look']], back: [['look', 'think']] }),
      p('rate', 'In place of the rate', 'You set how many turns it may take, and how much it can keep in mind. Without a limit, an agent that is stuck would go on for ever.', { lit: ['think', 'act', 'look'] }),
      p('round', 'One round', 'Think, act, look: that is one turn. Watch how many turns each goal needs, and what happens when you take a tool away.', { run: [['input', 'think'], ['think', 'act'], ['act', 'look'], ['look', 'think']] }),
    ],
  },
};

// The page about its uses: the name of it, and three examples.
const uses = (title, list) => ({ parts: { name: { x: 20, y: 25, text: title, tone: 'teal' }, ...Object.fromEntries(list.map((text, i) => [`use${i + 1}`, { x: 74, y: 9 + 16 * i, text }])) }, wires: list.map((_, i) => ['name', `use${i + 1}`]) });
const SHORT = { boundary: 'two sides', flowers: 'many kinds', tree: 'questions', clusters: 'groups', digits: 'pictures', squeeze: 'squeeze', letters: 'one by one', meanings: 'meanings', mood: 'mood', attention: 'attention', maze: 'reward', river: 'planning', hanoi: 'a rule', chess: 'judging', gan: 'new things', diffusion: 'cleaning', tokens: 'tokens', nextword: 'next word', rag: 'a library', agent: 'an agent' };
for (const [key, { what: [title, say], look, why, uses: list }] of Object.entries(FIRST)) MODELS[key].pages.unshift(p('what', title, say, { own: look }), p('why', 'What is it for?', why, { own: uses(SHORT[key], list) }));
for (const model of Object.values(MODELS)) newWords(model.pages).forEach((words, i) => { model.pages[i].words = words; });
module.exports = MODELS;
