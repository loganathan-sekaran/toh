const { Boundary, PATTERNS } = require('../core/boundary');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.floor(v * 1000) / 10}%`;
const some = ([key, name, about, more = {}]) => ({ key, name, about, better: 'high', format: percent, share: (v) => v, ...more });

module.exports = {
  key: 'boundary', name: 'Decision boundaries', level: 1, kind: 'Sorting into two groups',
  about: 'Why networks need hidden layers. Watch a border bend around the dots, and meet the XOR problem.',
  steps: 600, stepName: 'correction', speed: 3, markEvery: 10, freshData: true,
  create: (settings, seed) => new Boundary(settings, seed),
  defaults: { pattern: 'corners', units: 4, layers: 1, rate: 0.03 },
  settings: [
    { key: 'pattern', name: 'Choose the pattern', short: 'Pattern', options: PATTERNS },
    { key: 'units', name: 'Hidden units in each layer', short: 'Units', values: [0, 2, 3, 4, 8, 16], help: 'With none, the network is one neuron and its border is a straight line. Each unit adds one more line to bend the border with.' },
    { key: 'layers', name: 'Hidden layers', short: 'Layers', values: [1, 2], help: 'A second layer combines the shapes found by the first into more complicated ones. It does nothing if there are no units.' },
    { key: 'rate', name: 'Learning rate', values: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], help: 'How far each correction moves the weights.' },
  ],
  measures: [
    some(['unseen', 'Accuracy on new dots', 'The share of 200 dots it has never seen that fall on the right side of its border. Guessing would score about 50%.', { main: true }]),
    some(['training', 'Accuracy on its training dots', 'The same, for the 120 dots it learns from.']),
    { key: 'loss', name: 'Error (loss) on new dots', better: 'low', format: (v) => v.toFixed(2), share: (v) => Math.min(1, v), about: 'How little belief it gives to the right group. A coin toss scores 0.69. This keeps falling after the accuracy has stopped rising, as it grows surer.' },
  ],
  status(sim, s) {
    const lines = s.units === 0 ? 'one neuron, so its border is a straight line' : `${s.units} hidden units${s.layers > 1 ? ' in each of 2 layers' : ''}`;
    if (!sim.steps) return `This network has ${lines}. Its weights are random, so its first border means nothing.`;
    const share = sim.right(sim.train);
    return `${percent(share)} of its training dots are on the right side, after ${sim.steps} corrections. It has ${lines}.`;
  },
  watch: 'Blue dots are one group and orange dots the other. The background shows what the network would say about a dot in that place: the stronger the colour, the surer it is. The border is where the colours meet. Ringed dots are the ones it still gets wrong.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (now.training < 0.85) {
      if (s.units === 0 && s.pattern !== 'sides') return { name: 'Underfitting: too simple', good: false, text: 'A straight line cannot split this pattern, however long it trains. Give it hidden units in Design.' };
      return { name: 'Not learned yet', good: false, text: sim.steps < 300 ? 'Train for longer.' : 'If the score has stopped rising, the network is too small for this pattern, or it got stuck. Add units, add a layer, or try the same with new luck.' };
    }
    if (now.training - now.unseen > 0.05) return { name: 'Overfitting', good: false, text: 'It does better on its own dots than on new ones. Its border bends around single dots. With so few dots in the pattern, a smaller network may do better.' };
    if (now.unseen < 0.97) return { name: 'Nearly there', good: true, text: 'Most dots are on the right side. More training, or a few more units, may get the rest.' };
    return { name: 'Healthy', good: true, text: 'It gets new dots right as well as its own. The border follows the pattern and not the single dots.' };
  },
  ideas: [
    { term: 'Sorting into groups', say: 'Is this message spam or not? Is this fruit ripe or not? Many questions ask which group something belongs to. Learning to answer them is called classification.', picture: { kind: 'dots', dots: [[-0.7, 0.3, 0], [-0.5, -0.3, 0], [-0.3, 0.5, 0], [-0.6, -0.7, 0], [0.4, 0.2, 1], [0.7, -0.4, 1], [0.6, 0.7, 1], [0.3, -0.6, 1]], note: 'two groups of dots' }, see: 'Watch: blue dots and orange dots.' },
    { term: 'The decision boundary', say: 'A classifier splits the picture into areas, one for each answer. The border between them is called the decision boundary. Learning moves the border until the dots fall on the right sides.', picture: { kind: 'dots', dots: [[-0.7, 0.3, 0], [-0.5, -0.3, 0], [-0.3, 0.5, 0], [-0.6, -0.7, 0], [0.4, 0.2, 1], [0.7, -0.4, 1], [0.6, 0.7, 1], [0.3, -0.6, 1]], line: [[0.3, -0.5], [12, 0]], note: 'the border swings into place' }, see: 'Watch: the border is where the two colours meet.' },
    { term: 'A chance, not a verdict', say: 'The network does not simply say blue or orange. It gives a chance for orange, squeezed to lie between zero and one. Nine tenths means almost surely orange, and one tenth means almost surely blue. Close to the border it says about one half, because it is unsure.', picture: { kind: 'bars', labels: ['deep in the blue area', 'at the border', 'deep in the orange area'], from: [0.5, 0.5, 0.5], to: [0.03, 0.5, 0.97], note: 'chance of orange' }, see: 'Watch: strong colours are where it is sure.' },
    { term: 'The XOR problem', say: 'Put one group in two opposite corners, and the other group in the other two. No straight line can split them. In nineteen sixty nine this small puzzle showed what a single layer cannot do.', picture: { kind: 'dots', dots: [[-0.6, 0.6, 0], [-0.4, 0.4, 0], [0.6, -0.6, 0], [0.4, -0.4, 0], [0.6, 0.6, 1], [0.4, 0.4, 1], [-0.6, -0.6, 1], [-0.4, -0.4, 1]], line: [[-1, 0], [1, 0]], note: 'no line works' }, see: 'Design: set hidden units to 0 and watch it fail.' },
    { term: 'Hidden units', say: 'Give the network a few neurons in the middle, a hidden layer. Each one draws its own line. The last neuron then combines them. Two or three lines together can fence off a corner, or surround a ring.', picture: { kind: 'flow', boxes: ['position', 'line one', 'line two', 'combine', 'group'], note: 'several lines make a shape' }, see: 'Design: compare 2, 4 and 8 hidden units.' },
    { term: 'The bend', say: 'Lines added to lines only ever give another line. So each hidden neuron bends its answer before passing it on. One common bend, the ReLU, turns every number below zero into zero: five stays five, and minus three becomes zero. This bend is called the activation function. Without it, extra layers would be useless.', picture: { kind: 'dots', dots: [[-0.9, -0.8, 3], [-0.6, -0.76, 3], [-0.35, -0.6, 3], [-0.15, -0.28, 3], [0, 0, 3], [0.15, 0.28, 3], [0.35, 0.6, 3], [0.6, 0.76, 3], [0.9, 0.8, 3]], note: 'flat, steep, flat again' }, see: 'Inside every network in this app.' },
    { term: 'More layers', say: 'A second layer builds on the shapes made by the first. Winding patterns need this. But a network with many units can bend its border around single dots, and then it fails on new ones. A smaller network or more examples help against that.', picture: { kind: 'flow', boxes: ['lines', 'shapes', 'bigger shapes'], note: 'each layer builds on the last' }, see: 'Design: try the two spirals with one layer, then with two.' },
  ],
  notes: [
    { question: 'Does it need hidden units at all?', text: ['Try the simplest network first. If a straight line does the job, anything more is waste.', 'On the two sides pattern, one neuron with no hidden units gets every new dot right. On the opposite corners pattern, the same neuron does no better than a coin toss, however long it trains. Accuracy on new dots, middle of 10 runs of 600 corrections, opposite corners:'],
      bar: 'accuracy on new dots', rows: [['0 units', '50%, a coin toss', 0.5, false], ['2 units', '96%, but as low as 64% in one run', 0.96, false], ['3 units', '98%, but as low as 72% in one run', 0.985, false], ['4 units', '99%, never below 98%', 0.995, true], ['8 units', '99%, never below 98%', 0.995, false]],
      decision: '4 units. Two are enough on paper, because two lines can fence off the corners. But then every unit must land in the right place, and an unlucky start gets stuck. A little slack makes it reliable.', tryIt: [['Try 0 units', { units: 0 }], ['Try 2 units', { units: 2 }]] },
    { question: 'Wider, or deeper?', text: ['The two spirals need a much more winding border. You can add units to the one layer, or add a second layer. Accuracy on new dots, middle of 10 runs of 600 corrections:'],
      bar: 'accuracy on new dots', rows: [['4 units, 1 layer', '80%', 0.805, false], ['8 units, 1 layer', '83%', 0.835, false], ['16 units, 1 layer', '94%', 0.94, false], ['8 units, 2 layers', '97%, but one run got stuck at 46%', 0.97, false], ['16 units, 2 layers', '99%, never below 89%', 0.99, true]],
      decision: 'For the spirals, 16 units in 2 layers. Depth helps more than width here, and width makes depth dependable.', tryIt: [['Spirals, 1 layer of 16', { pattern: 'spiral', units: 16, layers: 1 }], ['Spirals, 2 layers of 16', { pattern: 'spiral', units: 16, layers: 2 }]] },
    { question: 'Which learning rate?', text: ['Measured with 8 units on the opposite corners pattern, middle of 10 runs of 600 corrections. The accuracy is nearly the same from 0.003 up, so the error is the better guide:'],
      bar: 'error on new dots, shorter is better', rows: [['0.001', 'error 0.66, still nearly guessing', 0.66, false], ['0.003', 'error 0.23', 0.23, false], ['0.01', 'error 0.03', 0.03, false], ['0.03', 'error 0.02', 0.02, true], ['0.1', 'error 0.02', 0.02, false], ['0.3', 'error 0.02, but 0.12 in the worst run', 0.02, false]],
      decision: '0.03. It is the smallest that reaches the lowest error in the time given.', tryIt: [['Try 0.001', { rate: 0.001 }]] },
  ],
  quiz: [
    q('Sorting into groups', 'Which of these is a classification question?', 'Is this photo a cat or a dog?', 'The answer is one of a fixed set of groups.', ['How much will this house cost?', 'The answer is a number, so that is regression.'], ['How many minutes will the bus take?', 'That asks for a number too, so it is regression.'], ['How tall will this child be?', 'That asks for a number, so it is not classification.']),
    q('The decision boundary', 'What is a decision boundary?', 'The border between the areas where the model gives different answers', 'Learning moves it until the examples fall on the right sides.', ['The edge of the picture', 'The picture could be any size. The border is about the answers.'], ['The number of examples it may use', 'That is the size of the training set.'], ['The highest score that the model can reach on the examples it was trained with', 'A score is a number. The boundary is a border in the picture.']),
    q('A chance, not a verdict', 'The network says 0.52 for a dot. What does that tell you?', 'The dot is close to the border and the network is unsure', 'A chance near one half means it could almost as well be the other group.', ['The network is certain', 'Certain would be close to 0 or close to 1.'], ['The network is 52% trained', 'It is a chance for this one dot. It says nothing about the training.'], ['The dot was given the wrong label by the person who made the examples', 'Nothing says that. A value near a half means it is unsure.']),
    q('The XOR problem', 'Why does a network without hidden units fail on the opposite corners pattern?', 'It can only draw one straight border, and no straight line splits those corners', 'However long it trains, there is no right answer for it to find.', ['It needs more training', 'More training cannot help when no straight line works.'], ['There are too few dots', 'More dots would show the same four corners.'], ['Its learning rate is too small, so the border never gets as far as the corners in time', 'No rate helps. One straight line cannot do it.']),
    q('Hidden units', 'What does each hidden unit add?', 'One more line that the network can build its border from', 'The last neuron combines the lines into a shape.', ['One more example for the network to learn its border from', 'Units are part of the network. Examples are the data.'], ['One more group to sort into', 'The number of groups is set by the outputs.'], ['One more layer', 'A unit is one part of a layer. It adds one line.']),
    q('The bend', 'What would happen to a network of many layers with no bends in between?', 'It could still only draw straight borders', 'Lines added to lines give a line, however many layers there are.', ['It would learn faster and better', 'It would be simpler, but it could never fit a curved pattern.'], ['It would stop working entirely', 'It would work, but only as well as one layer.'], ['It could draw any curve', 'Without bends, many layers together still make one straight step.']),
    q('More layers', 'When is a second hidden layer worth trying?', 'When the pattern is complicated and one layer keeps falling short', 'On the two spirals, 16 units got 94% with one layer and 99% with two.', ['Always, because more is better', 'On a simple pattern it adds weights to learn and gains nothing.'], ['When there are very few examples, and one layer cannot get enough out of them', 'A bigger network with few examples is more likely to memorise them.'], ['When training is too slow', 'A second layer makes training slower, not quicker.']),
    (r) => { const t = between(r, 96, 100), u = between(r, 70, 82); return q('More layers', `A big network scores ${t}% on its own dots and ${u}% on new ones. What is a sensible next step?`, 'Use a smaller network, or more examples', 'It has bent its border around single dots. Less freedom, or more dots, straightens it out.', ['Add many more units', 'That gives it even more freedom to follow single dots.'], ['Stop, since the first score is high', `The ${u}% on new dots is the score that counts.`], ['Train much longer on the same dots', 'Longer training on the same dots makes it learn them by heart even more.']); },
  ],
};
