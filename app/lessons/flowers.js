const { Flowers, INPUTS, MODELS } = require('../core/flowers');
const { between, plain, q } = require('../quiz-tools');

const percent = (v) => `${Math.floor(v * 1000) / 10}%`;
module.exports = {
  key: 'flowers', name: 'Three kinds of flower', level: 1, kind: 'Sorting into three groups', test: true,
  about: 'Tell irises apart by measuring them. The most used practice data in AI courses, and a lesson in choosing what to measure.',
  steps: 200, stepName: 'correction', speed: 2, markEvery: 4,
  create: (settings, seed) => new Flowers(settings, seed),
  defaults: { inputs: 'petals', model: 'line', rate: 0.03 },
  settings: [
    { key: 'inputs', name: 'What the model may see', short: 'Sees', options: INPUTS, help: 'These are called features. Which ones you choose often matters more than the model.' },
    { key: 'model', name: 'Choose the model', short: 'Model', options: MODELS },
    { key: 'rate', name: 'Learning rate', values: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], help: 'How far each correction moves the weights. The nearest flower model does not use it.' },
  ],
  measures: [
    { key: 'unseen', name: 'Accuracy on new flowers', main: true, better: 'high', format: percent, share: (v) => v, about: 'The share it gets right of 50 flowers kept back from training. Guessing among three kinds would score about 33%. With only 50 flowers, one flower is 2 points, so small differences mean little.' },
    { key: 'training', name: 'Accuracy on its training flowers', better: 'high', format: percent, share: (v) => v, about: 'The same for the 100 flowers it learns from.' },
  ],
  status(sim, s) {
    if (!sim.steps) return s.model === 'nearest' ? 'Press Train. This model only stores the 100 training flowers.' : 'Untrained: its three chances come from random weights. Press Train.';
    const right = Math.round(sim.right(sim.unseen) * 50);
    return `It gets ${right} of the 50 new flowers right, looking at ${INPUTS[s.inputs].name.toLowerCase()}. Ringed flowers are its mistakes.`;
  },
  watch: 'Each dot is one real flower, coloured by its true kind: blue is Setosa, orange is Versicolor, purple is Virginica. The background is the kind the model would answer there. With all four measurements the model works in four dimensions, which cannot be drawn, so only the flowers and the mistakes are shown.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (now.training - now.unseen > 0.1) return { name: 'Overfitting', good: false, text: 'It does better on its own flowers than on new ones. The measurements it sees overlap between kinds, so it has learned single flowers by heart.' };
    if (s.inputs === 'sepals' && now.unseen < 0.9) return { name: 'Looking at the wrong thing', good: false, text: 'Versicolor and Virginica have much the same sepals. No model can separate what the measurements do not. Let it see the petals.' };
    if (now.unseen < 0.85) return { name: 'Not learned yet', good: false, text: sim.steps < 150 ? 'Train for longer.' : 'If it has stopped rising, try a larger learning rate.' };
    return { name: 'Healthy', good: true, text: 'New flowers go about as well as its own. The few mistakes are flowers on the border between Versicolor and Virginica, where even the measurements disagree.' };
  },
  credit: 'Iris data: R. A. Fisher (1936), UCI Machine Learning Repository, CC BY 4.0.',
  ideas: [
    { term: 'A famous little data set', say: 'In nineteen thirty six, three kinds of iris were measured, fifty flowers of each. Students of statistics and AI have practised on these one hundred and fifty flowers ever since.', picture: { kind: 'cards', count: 15, note: 'every flower is one example' }, see: 'Watch: every dot is one of those flowers.' },
    { term: 'Features', say: 'The model never sees a flower. It sees four numbers, the length and width of two kinds of leaf. One flower, for example, is fifty one, thirty five, fourteen and two millimetres. The numbers you choose to describe something are called its features.', picture: { kind: 'flow', boxes: ['flower', 'ruler', 'numbers', 'model'], note: 'the model sees only the numbers' }, see: 'Design: choose what the model may see.' },
    { term: 'Good and bad features', say: 'Measured by their petals, the three kinds stand almost apart. Measured by their sepals, two of them are mixed up. No model can separate what the measurements do not.', picture: { kind: 'bars', labels: ['seeing petals', 'seeing sepals'], from: [0.33, 0.33], to: [0.96, 0.79], note: 'share of new flowers right' }, see: 'Design: switch between petals and sepals.' },
    { term: 'More than two answers', say: 'With three kinds, the network has three outputs, one score for each. The scores are turned into chances that add up to one. This step is called softmax. The scores three, two and one, for example, become sixty seven, twenty four and nine percent. The largest chance is the answer.', picture: { kind: 'bars', labels: ['Setosa', 'Versicolor', 'Virginica'], from: [0.33, 0.33, 0.33], to: [0.02, 0.86, 0.12], note: 'three chances that add up to one' }, see: 'Test: move the measurements and watch the three chances.' },
    { term: 'Holding some back', say: 'A hundred flowers are used for training, and fifty are locked away as the test set. Only the locked away flowers show whether the model learned about irises, or only about those hundred.', picture: { kind: 'cards', count: 12, note: 'some are kept for the test' }, see: 'Scores: new flowers against training flowers.' },
    { term: 'Same scale for all', say: 'One leaf is seven centimetres long, another is a few millimetres wide. If a feature has big numbers, it shouts down the others. So each one is first stretched to the same range, which is called normalisation. The smallest value becomes minus one, the largest becomes one, and one halfway between them becomes zero.', picture: { kind: 'bars', labels: ['petal length', 'petal width'], from: [0.9, 0.2], to: [0.6, 0.6], note: 'brought to the same scale' }, see: 'This is done to every flower before the model sees it.' },
  ],
  notes: [
    { question: 'Which measurements should it see?', text: ['Look at the data before choosing a model. Plotted by petals, the three kinds stand nearly apart. Plotted by sepals, two of them overlap. Accuracy on new flowers with the simplest model, average of 20 different splits of the flowers:'],
      bar: 'accuracy on new flowers', rows: [['Petals only', '96%', 0.959, true], ['Sepals only', '79%', 0.789, false], ['All four', '95%', 0.949, false]],
      decision: 'The two petal measurements. Adding the sepals brings nothing for this model, and two numbers can be drawn, so you can see what it does.', tryIt: [['Try sepals', { inputs: 'sepals' }], ['Try all four', { inputs: 'all' }]] },
    { question: 'Does it need hidden units?', text: ['If straight borders are enough, hidden units are waste. Accuracy on new flowers from the petals, average of 20 splits:'],
      bar: 'accuracy on new flowers', rows: [['No hidden units', '96%', 0.959, true], ['8 hidden units', '97%', 0.97, false], ['Nearest flower', '98%', 0.977, false]],
      decision: 'No hidden units. The others look one or two points better, but that is less than one flower in 50. When two models score the same, take the simpler one.', tryIt: [['Try 8 hidden units', { model: 'dense' }], ['Try the nearest flower', { model: 'nearest' }]] },
    { question: 'What does a memory do with bad measurements?', text: ['With good measurements the nearest flower model is excellent. Give every model only the sepals, and it falls the furthest. Accuracy on new flowers, average of 20 splits:'],
      bar: 'accuracy on new flowers', rows: [['No hidden units, sepals', '79% on new, 79% on its own', 0.789, false], ['8 hidden units, sepals', '79% on new, 81% on its own', 0.791, false], ['Nearest flower, sepals', '73% on new, 94% on its own', 0.734, false]],
      decision: 'Where kinds overlap, copying the single closest flower copies its luck too. The gap between 94% and 73% is what overfitting looks like.', tryIt: [['Nearest flower with sepals', { model: 'nearest', inputs: 'sepals' }]] },
    { question: 'Which learning rate?', text: ['Accuracy on new flowers after 200 corrections, average of 20 splits:'],
      bar: 'accuracy on new flowers', rows: [['0.001', '42%, barely started', 0.416, false], ['0.003', '68%', 0.678, false], ['0.01', '90%', 0.899, false], ['0.03', '96%', 0.959, true], ['0.1', '97%', 0.966, false], ['0.3', '97%', 0.968, false]],
      decision: '0.03. Larger rates get there sooner and end in the same place, but at 0.03 you can follow the borders as they move.', tryIt: [['Try 0.003', { rate: 0.003 }]] },
  ],
  quiz: [
    q('Features', 'What are features?', 'The numbers used to describe each example to the model', 'Here they are leaf lengths and widths. The model sees nothing else.', ['The answers the model gives', 'Those are its outputs.'], ['The mistakes that the model makes on each of its examples', 'Mistakes come from comparing outputs with the true answers.'], ['The kinds of flower', 'Those are the labels. Features are the measurements.']),
    q('Good and bad features', 'Two kinds of flower have the same sepals. You give the model only sepals. What can training achieve?', 'It cannot separate those two kinds, whatever the model', 'The information is simply not in the numbers it was given.', ['A bigger network will separate them', 'A bigger network can only memorise single flowers. It cannot find what is not there.'], ['With a smaller learning rate it will separate them in the end', 'That only changes how fast it learns.'], ['Longer training will separate them', 'No training can find a difference that is not in the data.']),
    q('More than two answers', 'What does softmax do?', 'Turns the scores into chances that add up to one', 'So the outputs can be read as how sure it is of each kind.', ['Makes the network smaller', 'It changes the outputs, not the size.'], ['Removes the wrong answers', 'All answers stay, each with its chance.'], ['Picks one of the answers at random, each with the same chance', 'It only turns scores into chances. The largest is then chosen.']),
    plain('maths', (r) => { const a = between(r, 55, 80), b = between(r, 5, 95 - a), c = 100 - a - b; return q('More than two answers', `The chances are Setosa ${b}%, Versicolor ${a}%, and the rest for Virginica. How much is left for Virginica?`, `${c}%`, `The three always add up to 100%, and 100 minus ${a} minus ${b} is ${c}.`, [`${100 - a}%`, 'That forgets to take away the chance for Setosa.'], [`${a + b}%`, 'That is the share of the other two together.'], ['It cannot be known', 'It can. The three chances add up to 100%.']); }),
    q('Holding some back', 'Why are 50 flowers kept out of training?', 'To test on flowers the model has never seen', 'A score on flowers it learned from can be nothing but memory.', ['To make training faster', 'It is a little faster, but that is not the reason.'], ['Because they are damaged', 'They are chosen at random. They are as good as the others.'], ['To train on them at the very end, as a last polish', 'Then no unseen flowers would be left to test on.']),
    q('Same scale for all', 'Why are the measurements brought to the same range first?', 'So that a feature with big numbers does not drown out the others', 'Centimetres or millimetres should not decide what matters.', ['So that all flowers get the same numbers and can be compared more easily', 'The differences between flowers are kept. Only the units change.'], ['So that fewer flowers are needed', 'It does not replace examples.'], ['So that the numbers look tidy', 'Looks are not the reason. Big numbers would drown out small ones.']),
    q('Holding some back', 'Model A scores 96% and model B 98% on 50 new flowers. What can you conclude?', 'Very little, since that is one flower of difference', 'With 50 flowers, one flower is 2 points. Repeat with other splits before deciding.', ['B is clearly the better model, since two percent is a large difference', 'One flower could go either way with a different split.'], ['A has overfitted', 'You would need its training score to say that.'], ['Both are useless', 'Both are good. They just cannot be told apart by one flower.']),
    q('A famous little data set', 'What is one row in this data set?', 'One flower: its four measurements and its kind', 'The measurements are the input and the kind is the label.', ['One kind of flower', 'There are three kinds but 150 rows.'], ['One measurement', 'Each row holds four measurements.'], ['All the flowers of one kind, measured together', 'A row is a single flower, not a whole kind.']),
  ],
};
