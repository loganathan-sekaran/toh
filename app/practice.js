// Practice questions for each lesson. A question has one right answer, and every choice
// carries its own explanation, so a wrong answer teaches something too.
//
// Some questions are written out. Others are made fresh each time by a function that
// takes a random-number source, so the numbers differ from one round to the next.
// `idea` names the idea in concepts.js to go back to if the question is missed.

const { between, pick, q } = require('./quiz-tools');
const { TRAINED } = require('./lessons');
const { addQuestions, gradeOf, questionsIn } = require('./classes');

const HANOI = [
  q('Reinforcement learning', 'What does the learner get told after each move?',
    'Only that the move cost 1', 'That cost is the whole signal. It has to work out for itself which moves were good.',
    ['Which move would have been better', 'Nobody tells it that. Being given the right answer would be supervised learning.'],
    ['How many moves are left', 'It is never told. Its notebook holds its own guesses of that, built from experience.']),
  q('The cost of a move', 'Why does charging 1 for every move lead to the shortest solution?',
    'The cheapest way to finish is the way with the fewest moves', 'Lowest total cost and fewest moves are the same thing when every move costs the same.',
    ['Because illegal moves cost more', 'They cost the same 1. They are avoided because they pay the cost and change nothing.'],
    ['Because the learner is told the shortest solution', 'It never is. It only ever sees the cost.']),
  q('Exploring', 'The Curiosity setting is at 100%. What happens in practice?',
    'Every practice move is random', 'It never uses what the notebook already knows, so it wanders. In the measurements this took about twice as many attempts.',
    ['It learns fastest', 'A little exploring does no harm, but all exploring means never building on what it has found.'],
    ['It stops practising', 'It still practises. It just chooses every move at random.']),
  q('A neural network and its weights', 'What changes inside a network when it learns?',
    'Its weights', 'The weights are the numbers that decide its answers. Learning adjusts them a little at a time.',
    ['The rules of the puzzle', 'The puzzle stays the same. The network never even sees the rules.'],
    ['The number of discs it can read', 'This network can read any number of discs from the start, because it reads them one at a time.']),
  q('Reading one disc at a time', 'Why can this network play a tower bigger than any it practised on?',
    'It reads one disc at a time with the same weights', 'Nothing in it depends on how many discs there are, so the rule it learned keeps working.',
    ['It has memorised every position', 'Positions triple with each disc. Memorising would fail on the first new size.'],
    ['It was trained on big towers too', 'Practice is usually only needed up to 4 discs.']),
  q('Backpropagation', 'The network picked a wrong move. What does backpropagation do?',
    'Traces the error back to the weights that caused it, and nudges each', 'It works backwards through the reading steps, sharing out the blame.',
    ['Replaces the network with the notebook', 'The notebook only supplies the right answer. The network itself is corrected.'],
    ['Starts the weights again at random', 'That would throw away everything learned. Each correction is a small nudge.']),
  q('A rule or a memory', 'A model solves every size it practised on. How do you find out whether it learned a rule?',
    'Test it on a size it never practised', 'A memory fails there and a rule carries over. Practised sizes cannot tell the two apart.',
    ['Check it solves the practised sizes again', 'A model that only memorised would pass that too.'],
    ['Count its weights', 'Size alone does not say what was learned.']),
  q('Starting small', 'Why does it start with 1 disc and not with 8?',
    'On 8 discs a beginner almost never reaches the end, so it learns nothing', 'It needs to finish sometimes to find out what works. Small puzzles make that possible.',
    ['Small puzzles use less memory', 'True, but not the reason. The reason is having something to learn from.'],
    ['The rules are different for 1 disc', 'The rules are the same at every size.']),
  q('Hyperparameters', 'Which of these is a hyperparameter?',
    'The learning rate', 'It is chosen by the designer before training and is not learned.',
    ['A weight in the network', 'Weights are learned during training. They are parameters, not hyperparameters.'],
    ['The move the network picks', 'That is its output.']),
  q('Hyperparameters', 'The network memory is set to 4 notes and it never gets past 2 discs. Why?',
    'The rule needs about 6 notes, so 4 cannot hold it', 'No amount of training fixes a model that is too small for the job.',
    ['It needs more practice moves', 'More practice does not help when the model cannot represent the answer.'],
    ['The learning rate is too high', 'The limit here is the size of the memory, whatever the learning rate.']),
  (random) => {
    const n = between(random, 4, 8), best = 2 ** n - 1;
    return q('The cost of a move', `What is the fewest number of moves for a tower of ${n} discs?`,
      String(best), `Each extra disc doubles the work and adds one: 2 to the power ${n}, minus 1.`,
      [String(2 ** n), `Close. It is one less: 2 to the power ${n}, minus 1.`],
      [String(2 ** (n - 1)), 'That is half of it. Each extra disc doubles the work and adds one.'],
      [String(3 * n), 'It grows much faster than that. It doubles with every disc.']);
  },
  (random) => {
    const n = between(random, 4, 6);
    return q('A rule or a memory', `How many different arrangements do ${n} discs have on 3 pegs?`,
      String(3 ** n), `Each disc can be on any of 3 pegs, so 3 multiplied by itself ${n} times.`,
      [String(2 ** n), 'That would be for 2 pegs. With 3 pegs each disc has 3 choices.'],
      [String(3 * n), 'The choices multiply, they do not add.'],
      [String(3 ** (n - 1)), `That is the count for ${n - 1} discs. One more disc triples it.`]);
  },
  (random) => {
    const k = between(random, 3, 9);
    return q('The notebook (Q-learning)', `A move costs 1 and lands in a position whose best guess is ${k} more moves. What does the notebook now write for that move?`,
      String(k + 1), 'One for this move, plus the best guess from where it landed.',
      [String(k), 'That leaves out the cost of the move just made.'],
      [String(k - 1), 'A move adds to the count, it does not reduce it.'],
      ['1', 'That would only be right if the move finished the puzzle.']);
  },
];

const RIVER = [
  q('Positions and moves', 'The farmer, wolf, goat and cabbage are all on the near bank. Which first move is allowed?',
    'Take the goat', 'That leaves the wolf with the cabbage, which is safe.',
    ['Take the wolf', 'That leaves the goat with the cabbage, and the goat eats it.'],
    ['Take the cabbage', 'That leaves the wolf with the goat, and the wolf eats it.'],
    ['Cross alone', 'That leaves the wolf with the goat and the goat with the cabbage.']),
  q('When memory is enough', 'Why does a lookup table learn this puzzle in about 2 attempts?',
    'There are only 10 safe positions, and it can remember the best move for each', 'Practice visits them all, so remembering covers the whole problem.',
    ['It understands the rules', 'It understands nothing. It stores one answer per position.'],
    ['It is a bigger model', 'It is the simplest of the three.']),
  q('Choosing the model', 'When is a rule-finding model worth choosing over a lookup table?',
    'When the problem is too big to remember, or keeps growing', 'Then memory cannot cover it and a rule can.',
    ['Always, because it is smarter', 'On this puzzle it is slower and gains nothing.'],
    ['Never', 'On the Tower of Hanoi the lookup table fails on every new size.']),
  q('The same learner', 'What had to change in the learner to teach it this puzzle?',
    'Nothing. Only the rules of the puzzle are new', 'The learner asks a puzzle six simple things and knows nothing else about it.',
    ['The reward', 'It is still a cost of 1 per move.'],
    ['The learning rate', 'The settings chosen for Hanoi were used unchanged.']),
  q('Positions and moves', 'What is the fewest number of crossings that gets everyone over?',
    '7', 'Goat over, back alone, wolf over, goat back, cabbage over, back alone, goat over.',
    ['3', 'The boat only holds one passenger, and some have to be brought back.'],
    ['4', 'One crossing each is not enough, because the farmer must also row back.'],
    ['9', 'It can be done in 7.']),
  q('Positions and moves', 'Why is it safe to leave the wolf alone with the cabbage?',
    'The wolf does not eat cabbage', 'Only two pairs are dangerous: the wolf with the goat, and the goat with the cabbage.',
    ['The farmer can see them from the boat', 'Watching does not help. What matters is who is left together.'],
    ['It is not safe', 'It is. The goat is the one that cannot be left with either of the others.']),
  q('Positions and moves', 'The wolf has just been taken across, and the goat is already there. What must the farmer do next?',
    'Take the goat back', 'Otherwise the wolf would be left alone with the goat. Going backwards for one step is part of the shortest solution.',
    ['Row back alone', 'That leaves the wolf with the goat on the far bank.'],
    ['Take the wolf back', 'That only undoes the last crossing.']),
  q('When memory is enough', 'How many safe positions does this puzzle have in all?',
    '10', 'There are 16 ways to place four things on two banks, and 6 of them leave something to be eaten.',
    ['16', 'That counts every arrangement, including the ones where something gets eaten.'],
    ['4', 'There are four things to move, but many more ways to arrange them.'],
    ['7', 'Seven is the number of crossings in the shortest solution.']),
  q('Choosing the model', 'Here the lookup table needs 2 attempts and the rule-finding network about 19. What does that show?',
    'A more capable model is not always the better choice', 'On a small, fixed problem the simplest model that covers it wins.',
    ['The network is broken', 'It works. It is simply doing more than this puzzle needs.'],
    ['Lookup tables are always best', 'On the Tower of Hanoi the table cannot cope with a new size at all.']),
  (random) => {
    const [who, left] = pick(random, [['wolf', 'the goat with the cabbage'], ['cabbage', 'the wolf with the goat']]);
    return q('Positions and moves', `From the start, the farmer tries to take the ${who}. Why is that refused?`,
      `It would leave ${left}`, 'Without the farmer, the wolf eats the goat and the goat eats the cabbage.',
      [`The ${who} is on the other bank`, 'At the start everyone is on the same bank.'],
      ['The boat is too small', 'The boat does hold the farmer and one other.']);
  },
];

const DIGITS = [
  q('Supervised learning', 'What makes this supervised learning?',
    'Every training picture comes with its correct label', 'The model is corrected against known answers.',
    ['The model explores by trial and error', 'That is reinforcement learning, as in the puzzle lessons.'],
    ['A person watches it train', 'Supervised refers to the labels, not to anyone watching.']),
  q('A picture is numbers', 'How does the network receive an 8 by 8 picture?',
    'As 64 numbers, one for the ink in each pixel', 'A picture is just a grid of numbers to a network.',
    ['As the name of the digit', 'The name is the label it has to work out.'],
    ['As 8 numbers, one per row', 'Every pixel has its own number: 8 times 8.']),
  q('A filter (convolution)', 'Why is a filter slid across the whole picture?',
    'So one small pattern can be found wherever it appears', 'The same stroke can be anywhere, and one filter covers every position.',
    ['To make the picture bigger', 'It does not enlarge anything. It looks for its pattern at each place.'],
    ['To delete the background', 'It measures how well each place matches its pattern.']),
  q('Pooling', 'What does pooling keep from each small block?',
    'The strongest response', 'It keeps whether the pattern was found nearby, and drops exactly where.',
    ['The average colour', 'This network keeps the maximum, not the average.'],
    ['Every value', 'Then nothing would shrink. Pooling exists to make the map smaller.']),
  q('Ten answers at once', 'The bars read 3: 70%, 8: 20%, others small. What is its answer?',
    '3', 'The digit with the largest share of belief is the answer.',
    ['8', '8 has the second largest share.'],
    ['It has no answer', 'It always answers with the largest share, however unsure it is.']),
  q('The error, and each correction', 'The learning rate is set to 1 and some runs fall to 9% correct. Why?',
    'Each correction is so big that it overshoots', 'The weights jump past the good values and never settle.',
    ['It has too few pictures', 'The pictures are the same as before. Only the step size changed.'],
    ['It is training too slowly', 'The opposite: the steps are too big, not too small.']),
  q('Batches', 'Why correct from 16 pictures at a time and not from 1?',
    'The average of 16 gives a steadier correction', 'One picture alone can pull the weights in an odd direction.',
    ['It is the only number that works', 'Other sizes work too. 16 was close to the best for a quarter of the work of 64.'],
    ['16 pictures are stored and the rest thrown away', 'All 1,200 are used. Each correction draws 16 of them at random.']),
  q('Something a little different', 'Every model drops sharply when the digit moves one pixel. What fixes it?',
    'Training on pictures that are nudged about', 'A model copes with the kinds of change it has been shown. This is data augmentation.',
    ['A higher learning rate', 'That changes how fast it learns, not what it has seen.'],
    ['Training on the same pictures for longer', 'It would learn those positions even more firmly.']),
  q('Plain memory', 'The nearest-example memory scores highest here. What is its price?',
    'It must store every picture and search them all for each answer', 'About 76,800 numbers against 610 for the convolutional network.',
    ['It cannot be tested', 'It is tested on the same unseen pictures as the others.'],
    ['It needs a label for every pixel', 'It needs one label per picture, like the others.']),
  (random) => {
    // the unseen scores are in the range measured for each number of pictures
    const [count, low] = pick(random, [[20, 60], [50, 76]]), train = 100, unseen = low + between(random, 0, 6);
    return q('Overfitting', `Trained on ${count} pictures, it scores ${train}% on those and ${unseen}% on new pictures. What has happened?`,
      'Overfitting: it learned those pictures by heart', 'A high score on its own pictures with a much lower one on new pictures is the sign.',
      ['It needs a higher learning rate', `It already fits its training pictures at ${train}%. The trouble is new pictures.`],
      ['It is working well', `${unseen}% on new pictures is what counts, and with enough pictures it reaches over 90%.`],
      ['The test pictures are wrong', 'The same test pictures give over 90% when it trains on enough examples.']);
  },
  (random) => {
    const train = between(random, 30, 55), unseen = train - between(random, 0, 4);
    return q('The error, and each correction', `After 600 corrections it scores ${train}% on its training pictures and ${unseen}% on new ones. What is the likeliest cause?`,
      'It has not learned enough yet: the learning rate is too small or it needs longer', 'Both scores are low and close together, so it is not memorising. Of these three, not having learned enough yet is the one that fits.',
      ['Overfitting', 'Overfitting shows a high training score and a low unseen one. Here both are low.'],
      ['Too many training pictures', 'More pictures do not hold the training score down like this.']);
  },
  (random) => {
    const total = pick(random, [200, 300, 400, 500]), right = Math.round(total * between(random, 80, 97) / 100);
    const share = Math.round(1000 * right / total) / 10;
    return q('Accuracy', `It answers ${right} of ${total} unseen pictures correctly. What is its accuracy?`,
      `${share}%`, `Accuracy is the share it gets right: ${right} divided by ${total}.`,
      [`${Math.round(1000 * (total - right) / total) / 10}%`, 'That is the share it got wrong, which is the error rate.'],
      [`${right}%`, 'That is the count of right answers, not the share.'],
      [`${Math.round(share / 2 * 10) / 10}%`, `Divide the right answers by all the pictures: ${right} out of ${total}.`]);
  },
];

const BASICS = [
  q('What is AI?', 'What makes an AI program different from an ordinary program?',
    'It works out its own rules from examples', 'Nobody writes the rules for it. It learns them.',
    ['It runs on a faster computer', 'Speed is not the difference. How it gets its rules is.'],
    ['A person writes every rule for it', 'That describes an ordinary program.']),
  q('Learning from examples', 'What usually makes a model better at its job?',
    'More good examples to learn from', 'Like a person, it learns the pattern from seeing many cases.',
    ['A longer name', 'A name changes nothing about what it has learned.'],
    ['Fewer examples', 'With too few examples it can only learn those by heart.']),
  q('Everything becomes numbers', 'How does a machine "see" a picture?',
    'As a grid of numbers, one for each dot', 'Each number says how light or dark that dot is.',
    ['As a drawing, the way we do', 'It has no eyes. It only ever receives numbers.'],
    ['As one single number', 'One number could not describe a whole picture.']),
  q('A model', 'In a model, what decides the answer that comes out?',
    'The settings of its dials (its weights)', 'Change the dials and the same input gives a different answer.',
    ['The colour of the screen', 'The screen only shows what the model works out.'],
    ['Luck', 'For the same input and the same dials, it gives the same answer every time.']),
  q('Training', 'What happens over and over during training?',
    'Guess, check the guess, adjust the dials a little', 'Thousands of small adjustments add up to a model that works.',
    ['The model is switched off and on', 'Nothing would be learned that way.'],
    ['A person types in the right dial settings', 'Nobody knows the right settings in advance. Training finds them.']),
  q('Mistakes are the teacher', 'What should happen to the error as training goes on?',
    'It should get smaller', 'A shrinking error means the guesses are getting closer to the truth.',
    ['It should get bigger', 'A growing error means something is going wrong, such as steps that are too big.'],
    ['It should stay the same', 'Then the model is not learning anything.']),
  q('The real test', 'Why test a model on examples it has never seen?',
    'To check it learned the pattern, not just those examples by heart', 'Only new examples show whether it can cope with the real world.',
    ['To save time', 'It is about fairness of the test, not speed.'],
    ['Because the old examples are lost', 'They are still there. They just cannot prove much.']),
  q('Three ways to learn', 'A program learns a game by playing it and seeing what scores well. Which kind of learning is that?',
    'Learning by trying (reinforcement learning)', 'Nobody shows it the right moves. It finds out from the results.',
    ['Learning with answers (supervised learning)', 'That needs every example to come with its correct answer.'],
    ['Finding groups (unsupervised learning)', 'That is for examples with no answers and no score.']),
  (random) => {
    const total = pick(random, [10, 20, 50]), right = Math.round(total * pick(random, [0.6, 0.7, 0.8, 0.9]));
    return q('The real test', `A model is shown ${total} new pictures and gets ${right} right. How many did it get wrong?`,
      String(total - right), `${total} take away ${right}. Those mistakes are what it still has to learn from.`,
      [String(right), 'That is how many it got right.'],
      [String(total), 'That is how many it was shown.']);
  },
];

DIGITS.push(
  q('Which mistakes it makes', 'The confusion table shows a large number in the row for 4 and the column for 9. What does it mean?',
    'Many 4s were read as 9', 'Rows are the true digit and columns are the answer given.',
    ['Many 9s were read as 4', 'That would be the row for 9 and the column for 4.'],
    ['4 and 9 were both read correctly', 'Correct answers are on the diagonal, where the row and the column are the same digit.']),
  q('The error, and each correction', 'During healthy training, what happens to the error (loss) and to the accuracy?',
    'The error falls and the accuracy rises', 'Training pushes the error down, and more right answers follow.',
    ['Both rise', 'Over a healthy run the error comes down. An error on unseen pictures that keeps rising while training goes on is a sign of memorising.'],
    ['Both fall', 'From one mark to the next both can dip for a moment, but over a healthy run the error goes down and the accuracy goes up.']),
  (random) => {
    const training = between(random, 93, 97), unseen = training - between(random, 0, 3), moved = between(random, 35, 60);
    return q('Something a little different', `Scores: ${training}% on training pictures, ${unseen}% on unseen ones, ${moved}% when moved one pixel. What should you do?`,
      'Train with pictures that are nudged about', 'It reads new pictures well but has never seen a digit in another position.',
      ['Give it more of the same pictures', 'Training and unseen scores already agree, so it is not memorising. The weakness is position.'],
      ['Nothing, it is finished', `${moved}% on pictures moved by a single pixel means it would fail on real handwriting.`]);
  },
);

// "You have this problem: which would you try first?" A fresh problem is drawn each time.
// Each problem lists its own wrong choices, with the reason each is wrong for that problem.
const PIXELS = ['Dense network', 'It would treat every pixel as unrelated to its neighbours, and would have to learn each position separately.'];
const NO_ORDER = ['Recurrent network', 'That reads a sequence in order. A picture has no reading order.'];
const NOT_NEIGHBOURS = ['Convolutional network', 'Its filters look for patterns among neighbours. The columns of a table are not neighbours in that sense.'];
const NOT_SEQUENCE = ['Recurrent network', 'The rows of this table are separate cases, not steps of one sequence.'];
const TABLE = ['Lookup table', 'It can only answer for inputs it has stored exactly, and new ones are never exactly the same.'];
const LABELLER = ['A network that only labels its input', 'Labelling says what something is. It does not make anything new.'];
const NEEDS_LABELS = ['A network trained on labelled examples', 'There are no labels to train it on.'];
const CASES = [
  [['photos of leaves, to tell healthy from diseased', 'Convolutional network', 'Pictures are a grid where nearby pixels belong together, which is what sliding filters are built for.', PIXELS, NO_ORDER, TABLE],
    ['X-ray pictures, to find broken bones', 'Convolutional network', 'It is a picture task, so filters that find a pattern anywhere are the natural fit.', PIXELS, NO_ORDER, TABLE],
    ['a table of house sizes, ages and prices, to predict the price', 'Dense network', 'Plain rows of numbers have no grid or order to exploit, so a dense network is the usual start.', NOT_NEIGHBOURS, NOT_SEQUENCE, TABLE],
    ['a table of customers with age, income and visits, to predict who will leave', 'Dense network', 'It is a table of numbers with no special layout, the home ground of a dense network.', NOT_NEIGHBOURS, NOT_SEQUENCE, TABLE]],
  [['long recordings of speech, to write down what was said', 'Recurrent network or transformer', 'Speech unfolds over time and varies in length, so it needs a network that reads a sequence.', TABLE, LABELLER],
    ['sentences in one language, to translate into another', 'Recurrent network or transformer', 'Both the input and the output are sequences of words, where order matters and length varies.', TABLE, LABELLER]],
  [['machine readings with no labels, to notice when something unusual happens', 'Autoencoder', 'It needs no labels: it learns what normal readings look like, and the ones it cannot rebuild well are the unusual ones.', NEEDS_LABELS, TABLE],
    ['thousands of face photos, to create new faces that do not exist', 'Generative network', 'Making new examples is what generative networks are trained for.', LABELLER, TABLE]],
];
const chooser = (group) => (random) => {
  const [problem, right, why, ...wrong] = pick(random, group);
  return q('How to choose', `You have ${problem}. Which would you try first?`, right, why, ...wrong);
};

const NETWORKS = [
  ...CASES.map(chooser),
  q('Why there are different networks', 'What is the main difference between kinds of network?',
    'How their steps are wired together', 'The wiring is chosen to match the shape of the data.',
    ['The colour of their output', 'Networks have no colour. They differ in structure.'],
    ['Only how many weights they have', 'Size matters, but two networks of the same size can be wired very differently.']),
  q('Dense network', 'Why is a dense network a reasonable first thing to try on a table of numbers?',
    'It assumes nothing about how the inputs are laid out', 'A table has no neighbours or order for a network to exploit.',
    ['It is always the most accurate', 'Not on pictures or text, where networks built for those do better.'],
    ['It needs no training', 'Every network has to be trained.']),
  q('Convolutional network', 'What lets a convolutional network recognise a shape anywhere in a picture?',
    'The same small filter is slid over every position', 'So what it learns in one place works in every place.',
    ['It memorises every picture', 'It keeps a few small filters, not the pictures.'],
    ['It looks at one pixel only', 'A filter looks at a small patch of pixels together.']),
  q('Recurrent network', 'Why can a recurrent network read inputs of different lengths?',
    'It reads one piece at a time with the same weights', 'Nothing in it is tied to a fixed length.',
    ['It cuts every input to the same length', 'It does not need to. It simply keeps reading.'],
    ['It has a separate set of weights for each length', 'That would not generalise. One set is reused at every step.']),
  q('Attention and transformers', 'What does attention let a network do?',
    'Let each piece of the input look at the others and weigh which matter', 'That is why it handles long sentences well.',
    ['Read the input backwards', 'Direction is not the point. Looking across the whole input is.'],
    ['Ignore most of the input for good', 'It weighs every piece afresh each time. Nothing is thrown away.']),
  q('Autoencoder', 'An autoencoder is trained without labels. What is it asked to do?',
    'Rebuild its own input after squeezing it into a few numbers', 'The squeeze forces it to keep only what matters.',
    ['Guess a label nobody gave it', 'There are no labels at all. The input is its own target.'],
    ['Sort the inputs by size', 'It learns a compact description, not an ordering.']),
  q('Generative networks', 'In a generative adversarial network, what do the two networks do?',
    'One makes fakes and the other tries to catch them', 'Each gets better by trying to beat the other.',
    ['Both label pictures', 'Neither labels. One creates, the other judges real against fake.'],
    ['Both make fakes', 'Only one creates. The other judges real against fake.']),
  q('When not to use a network', 'A puzzle has ten positions and never changes. What is the sensible model?',
    'A lookup table', 'When everything can be remembered, remembering is quickest and simplest.',
    ['The largest network available', 'Extra power costs training time and gains nothing here.'],
    ['A generative network', 'Nothing new needs to be created.']),
  q('How to choose', 'After picking a network that seems to fit, what should you do?',
    'Measure it and compare with something simpler', 'A choice is only justified by results on examples it has not seen.',
    ['Trust the choice and stop', 'Even a sensible choice can lose to a simpler one, as the lessons show.'],
    ['Make it as big as possible', 'Bigger is slower and can memorise. Size should follow from measurements.']),
];

const PRACTICE = { basics: BASICS, networks: NETWORKS, hanoi: HANOI, river: RIVER, digits: DIGITS, ...require('./courses').QUESTIONS };
for (const lesson of TRAINED) PRACTICE[lesson.key] = lesson.quiz;
addQuestions(PRACTICE); // and the questions for each class, as `lesson@class`

function shuffled(list, random) {
  const out = list.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// A fresh round: `count` questions in a new order, each with its choices in a new order.
// Each question says where it comes `from`, so that a missed one can be asked again.
function ask(from, random) {
  const item = PRACTICE[from.lesson][from.index], question = typeof item === 'function' ? item(random) : item;
  return { ...question, from, options: shuffled(question.options, random) };
}
const everyOf = (lesson) => PRACTICE[lesson].map((_, index) => ({ lesson, index }));
function buildRound(lesson, random = Math.random, count = questionsIn(gradeOf(lesson))) {
  return shuffled(everyOf(lesson), random).slice(0, count).map((from) => ask(from, random));
}

// The daily mix: up to four questions that were missed before, filled up with others from the
// lessons that were already practised.
function buildMix(missed, lessons, random = Math.random, count = 6) {
  const valid = missed.filter((m) => PRACTICE[m.lesson] && PRACTICE[m.lesson][m.index]), again = shuffled(valid, random).slice(0, 4);
  const others = shuffled(lessons.filter((l) => PRACTICE[l]).flatMap(everyOf), random).filter((o) => !again.some((a) => a.lesson === o.lesson && a.index === o.index));
  return shuffled([...again, ...others.slice(0, count - again.length)], random).map((from) => ({ ...ask(from, random), again: again.includes(from) }));
}

// Whether a new round of this lesson can bring questions the last one did not have.
const hasMore = (lesson, count = questionsIn(gradeOf(lesson))) => PRACTICE[lesson].length > count;

// The small test at the start: questions from several lessons, each lesson asked at most once
// while there are others.
// `own` is the lesson with the maths of the class, which brings the first questions, if there is one.
function buildTest(lessons, count, own, random = Math.random) {
  const first = shuffled(lessons.filter((l) => l !== own), random).map((l) => shuffled(everyOf(l).filter((f) => !own || f.index < PRACTICE[l].length - 1), random));
  const froms = own ? shuffled(everyOf(own), random).slice(0, Math.floor(count / 2)) : [];
  for (let k = 0; froms.length < count && k < 12; k++) for (const list of first) if (list[k] && froms.length < count) froms.push(list[k]);
  return froms.map((from) => ask(from, random));
}

module.exports = { PRACTICE, buildRound, buildTest, buildMix, shuffled, hasMore };
