// One more idea for each lesson, with a question, for the older classes: `ten` for classes 9
// and 10, `twelve` for classes 11 and 12, where derivatives, matrices and logarithms are at hand.
const { q } = require('../quiz-tools');
const { show, flow, bars, idea } = require('./easy');
const deep = (term, say, picture, ask, right, why, ...wrong) => ({ idea: idea(term, say, picture), quiz: q(term, ask, right, why, ...wrong) });
const net = (backwards) => ({ kind: 'flow', boxes: ['in', 'layer', 'layer', 'error'], backwards, note: backwards ? 'blame goes back' : 'numbers go forward' });

const DEEPER = {
  basics: {
    ten: deep('Three sets, not two', 'You try ten settings and keep the one that does best on the test. Then the test is no longer fair, because you chose by it. So serious work has three parts, training, validation for choosing, and a test that is opened only once.', flow(['training', 'validation', 'test'], 'open the last one only once'),
      'You chose your settings by their score on the test set. What is wrong with that score?', 'It is too good, because you picked by it', 'The best of many tries is partly luck. A fresh set is needed for an honest score.', ['Nothing, that is what a test is for', 'A test is for measuring once, not for choosing.'], ['It is too low', 'Choosing the best pushes it up, not down.']),
    twelve: deep('Bias and variance', 'A model that is too simple errs in the same way every time. That is bias. One that is too flexible gives a different answer for every sample. That is variance. The expected squared error is bias squared, plus variance, plus noise that nobody can remove.', bars(['bias squared', 'variance', 'noise'], [0.8, 0.1, 0.2], [0.1, 0.7, 0.2], 'from too simple to too flexible'),
      'Training error is tiny, and it changes a lot from sample to sample on new data. What dominates?', 'Variance', 'More data or a simpler model reduces it.', ['Bias', 'Then the training error would be large as well.'], ['Noise', 'Noise would also show in the training error.']),
  },
  networks: {
    ten: deep('Counting the weights', 'A dense layer with sixty four inputs and one hundred units has six thousand four hundred weights, plus one hundred bases. A filter of three by three has nine weights and one base, wherever it is used. Sharing weights saves a huge number of them.', bars(['dense layer', 'eight small filters'], [0, 0], [1, 0.02], 'numbers to learn'),
      'A dense layer has 20 inputs and 5 units, each with a base. How many numbers does it learn?', '105', '20 × 5 weights and 5 bases.', ['100', 'The 5 bases are missing.'], ['25', 'Every unit has a weight for every input, so multiply.']),
    twelve: deep('Any continuous function', 'One hidden layer with enough units can come as close as you like to any continuous function on a bounded range. That is a theorem. It does not say how many units you need, or that training will find them. So depth and structure still matter.', show('networks', 'enough units can fit any curve'),
      'What does the universal approximation theorem promise?', 'That suitable weights exist', 'It says nothing about finding them, or about how many units it takes.', ['That training always finds them', 'It is about existence, not about training.'], ['That one unit is enough', 'It speaks of enough units, and that can be very many.']),
  },
  line: {
    ten: deep('The best line, exactly', 'For a straight line you need no training at all. The best line passes through the point of the two means, and there is a formula for its slope. Training by small steps ends at the same line. It is only needed when there is no formula, as with deeper networks.', { kind: 'dots', dots: [[-0.8, -0.6], [-0.4, -0.2], [0, 0], [0.4, 0.3], [0.8, 0.65]], line: [[-0.2, 0.5], [0.78, 0.03]], note: 'through the point of the means' },
      'Mean size is 5 and mean price is 7. The best line has slope 1.2. What is its base?', '1', 'It passes through (5, 7): 7 - 1.2 × 5 = 1.', ['7', 'That is the mean price, not the price at size 0.'], ['13', 'Subtract 1.2 × 5, do not add it.']),
    twelve: deep('The gradient by hand', 'The error is the mean of the squared misses. Its derivative for the weight is twice the mean of miss times input. For the base it is twice the mean of the misses. When both are nought, the misses are balanced, and the line has settled.', net(true),
      'Misses (prediction minus price) are 1 and -1 at sizes 2 and 4. What is the derivative of the mean squared error for the weight?', '-2', '2 × mean of (1 × 2, -1 × 4) = 2 × (-1).', ['0', 'That is the derivative for the base. The misses cancel, but the products do not.'], ['-1', 'The factor 2 from the square is missing.']),
  },
  boundary: {
    ten: deep('XOR with two lines', 'Call the corners nought nought and one one group A, the other two group B. Take two lines, x plus y equals a half, and x plus y equals one and a half. Group B lies between them. Two hidden units draw the lines, and the last one says between or not.', { kind: 'dots', dots: [[-0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 1], [0.5, -0.5, 1]], line: [[-1, -0.5], [-1, 0.5]], note: 'group B is between the lines' },
      'Which point lies between x + y = 0.5 and x + y = 1.5?', '(1, 0)', '1 + 0 = 1, and that is between 0.5 and 1.5.', ['(0, 0)', 'Its sum is 0, below both lines.'], ['(1, 1)', 'Its sum is 2, above both lines.']),
    twelve: deep('The logistic function', 'The logistic function squeezes any number into nought to one. It is one divided by one plus e to the minus z. Its derivative is p times one minus p, largest in the middle and almost nought at the ends. So a unit that is very sure hardly learns.', bars(['p is 0.5', 'p is 0.9', 'p is 0.99'], [0, 0, 0], [1, 0.36, 0.04], 'how strongly it can still learn'),
      'The logistic function gives p = 0.8. What is its derivative there?', '0.16', '0.8 × 0.2.', ['0.8', 'That is the value, not the slope.'], ['0.25', 'That is the largest slope, reached at p = 0.5.']),
  },
  flowers: {
    ten: deep('Putting features on one scale', 'Subtract the mean of a feature and divide by its standard deviation. Then every feature has mean nought and spread one. A value of two now means the same for each of them, two deviations above the usual.', bars(['length, before', 'width, before', 'both, after'], [0, 0, 0], [1, 0.1, 0.5], 'one common scale'),
      'Petal lengths have mean 4 cm and standard deviation 2 cm. What is the scaled value of 7 cm?', '1.5', '(7 - 4) / 2.', ['3', 'Now divide by the standard deviation.'], ['3.5', 'Take away the mean before dividing.']),
    twelve: deep('Softmax', 'Three scores become chances like this. Raise e to each score, then divide by the sum of all three. The larger score wins more than its share, and all chances stay above nought. Adding the same number to every score changes nothing.', bars(['score 2', 'score 1', 'score 0'], [0.33, 0.33, 0.33], [0.67, 0.24, 0.09], 'scores become chances'),
      'You add 5 to all three scores. What happens to the softmax chances?', 'Nothing', 'The factor e⁵ is in the top and in the bottom, and cancels.', ['They all grow', 'They must still add up to 1.'], ['The largest reaches 1', 'Only the differences between the scores count.']),
  },
  clusters: {
    ten: deep('What it makes smaller', 'Add up the squared distance from every dot to its centre. Joining the nearest centre can only make that sum smaller, and so can moving to the mean. It can never rise, so the method must come to rest. But it may rest in a poor place.', bars(['start', 'step 1', 'step 2', 'step 3'], [1, 1, 1, 1], [1, 0.6, 0.45, 0.43], 'it never goes up'),
      'A group has points at 2, 4 and 9 on a line. Where does its centre move?', '5', 'The mean is (2 + 4 + 9) / 3.', ['4', 'That is the median, the middle point.'], ['5.5', 'That is halfway between the ends.']),
    twelve: deep('Why the mean', 'Take the sum of squared distances to a point c and set its derivative to nought. The solution is the mean. With plain distances, not squared, on a line, you would get the median. So the choice of the error decides what a centre is.', { kind: 'dots', dots: [[-0.9, 0.8], [-0.6, 0.15], [-0.3, -0.25], [0, -0.4], [0.3, -0.25], [0.6, 0.15], [0.9, 0.8]], movers: [[[-0.9, 0.8], [0, -0.4], 1]], note: 'lowest at the mean' },
      'Which c makes (1 - c)² + (2 - c)² + (9 - c)² smallest?', '4', 'The derivative is nought at the mean, 12 / 3.', ['2', 'The median makes the plain distances smallest, not their squares.'], ['5', 'That is halfway between the ends.']),
  },
  digits: {
    ten: deep('How big is the result?', 'Slide a filter of three by three over a picture of eight by eight. It fits in six places across and six down, so the result is six by six. In general you lose the filter size minus one. Pooling in blocks of two then halves each side.', { kind: 'grid', mode: 'window', note: 'six places across' },
      'A 5 × 5 filter slides over a 28 × 28 picture without going over the edge. How big is the result?', '24 × 24', '28 - 5 + 1 = 24.', ['23 × 23', 'The first position counts too: 28 - 5 + 1.'], ['28 × 28', 'It would have to go over the edge for that.']),
    twelve: deep('Cross entropy', 'The error here is minus the logarithm of the chance given to the right digit. If that chance is one, the error is nought. If it goes towards nought, the error grows without limit. So being sure and wrong is punished most of all.', bars(['chance 0.9', 'chance 0.5', 'chance 0.01'], [0, 0, 0], [0.02, 0.15, 1], 'the error'),
      'The right digit gets the chance 1/e². What is the error, with natural logarithms?', '2', '-ln(e⁻²) = 2.', ['e²', 'Take the logarithm of the chance.'], ['0.14', 'That is the chance itself.']),
  },
  squeeze: {
    ten: deep('How strongly it squeezes', 'A picture of sixty four numbers goes through a gap of two. That is one thirty second of the size. What is lost cannot come back. It is a lossy way to store, like a photo saved small, and unlike a zip file, which loses nothing.', bars(['picture', 'code'], [1, 1], [1, 0.03], '64 numbers become 2'),
      'A picture of 28 × 28 numbers is squeezed to 16. By what factor is it smaller?', '49', '784 / 16.', ['1.75', 'The picture has 28 × 28 numbers, not 28.'], ['768', 'That is the difference. Divide.']),
    twelve: deep('A line is a special case', 'Leave out all the bends, and the best this network can do is well known. It projects the pictures onto the plane in which they spread the most. That is principal component analysis, built from the eigenvectors of the covariance matrix. The bends let it use curved surfaces.', { kind: 'dots', dots: [[-0.8, -0.5], [-0.5, -0.4], [-0.1, 0], [0.2, 0.05], [0.5, 0.4], [0.8, 0.5]], line: [[-0.5, 0], [0.68, 0]], note: 'the direction of the largest spread' },
      'What does a linear autoencoder with 2 code numbers find?', 'The plane of the two largest spreads', 'The same plane as principal component analysis.', ['The mean picture only', 'With no code number at all it could only do that.'], ['Any curved surface', 'Curves need bends, and a linear network has none.']),
  },
  letters: {
    ten: deep('Chances of a whole word', 'The chance of a word is the product of the chances of its letters, each given the ones before. Many factors below one make a very small number. So long words always look unlikely, and one compares by the average for each letter.', bars(['1 letter', '2 letters', '3 letters', '4 letters'], [0, 0, 0, 0], [0.5, 0.25, 0.125, 0.06], 'half, and half again'),
      'Three letters have the chances 0.5, 0.4 and 0.5. What is the chance of the word?', '0.1', '0.5 × 0.4 × 0.5.', ['1.4', 'That adds them. Chances one after another are multiplied.'], ['0.47', 'That is their mean.']),
    twelve: deep('Vanishing gradients', 'Blame travels back through every letter, and at each step it is multiplied by a derivative. If the factor is a half, only a thousandth is left after ten letters. So a plain recurrent network learns little from far back. Gates, and later attention, were invented for that.', bars(['1 back', '3 back', '6 back', '10 back'], [0, 0, 0, 0], [0.5, 0.13, 0.02, 0.001], 'the blame that arrives'),
      'The gradient is multiplied by 0.5 at each step back. About how much is left after 10 steps?', '0.001', '2¹⁰ is 1024.', ['0.05', 'That takes 0.5 × 0.1. The factors multiply.'], ['0', 'It becomes tiny, but not nought.']),
  },
  meanings: {
    ten: deep('Measuring the angle', 'Draw two words as arrows from the middle. If the angle between them is nought degrees, they are as alike as possible. At ninety degrees they have nothing in common. The cosine of the angle turns this into a number from one down to minus one.', bars(['same direction', 'right angle', 'opposite'], [0.5, 0.5, 0.5], [1, 0.5, 0.02], 'from alike to opposite'),
      'Two word arrows form an angle of 60°. What is their cosine similarity?', '0.5', 'cos 60° = 1/2.', ['0.87', 'That is sin 60°.'], ['60', 'The similarity is the cosine, between -1 and 1.']),
    twelve: deep('Sums with meanings', 'In large word maps, king minus man plus woman lands near queen. The difference of two vectors can stand for a relation. It works for some relations and fails for many, so take it as a hint of structure and not as a law.', show('meanings', 'differences carry meaning'),
      'a = (3, 1), b = (1, 0), c = (1, 2). What is a - b + c?', '(3, 3)', 'Entry by entry: 3 - 1 + 1 and 1 - 0 + 2.', ['(5, 3)', 'b has to be taken away.'], ['(1, -1)', 'c has to be added.']),
  },
  mood: {
    ten: deep('Adding up the evidence', 'Each word adds its weight to a total. The total is then turned into a chance. Nought means fifty fifty. So two weak happy words can outweigh one sad word, and what counts is the sum, never a single word.', { kind: 'words', words: ['good', 'nice', 'slow'], weights: [0.6, 0.5, 0.8], note: '1.2 + 0.9 - 1.6 = 0.5' },
      'The weights are good +1.2, nice +0.9 and slow -1.6. What does it say about "good, nice, slow"?', 'Slightly happy', 'The total is +0.5.', ['Sad, because slow weighs most', 'The total counts, not the heaviest word.'], ['Exactly fifty fifty', 'Then the total would have to be 0.']),
    twelve: deep('Weights are log odds', 'The total of a logistic model is the logarithm of the odds, happy against sad. So a weight of ln two doubles the odds each time the word appears. That makes these weights easy to read, which is one reason such models are still used.', bars(['no word', 'once', 'twice'], [0, 0, 0], [0.5, 0.67, 0.8], 'the chance of happy, odds doubled each time'),
      'The odds happy to sad are 1 : 1. A word with weight ln 3 appears. What is the chance of happy now?', '75%', 'The odds are 3 : 1, so 3 of 4.', ['33%', 'The odds went up in favour of happy.'], ['3%', 'ln 3 multiplies the odds by 3.']),
  },
  attention: {
    ten: deep('A weighted mean', 'The answer of attention is a weighted mean. If it looks with seventy percent at the number ten and with thirty percent at the number twenty, the answer is seven plus six, which is thirteen. The sharper the look, the closer to a single value.', bars(['looks at 10', 'looks at 20'], [0.5, 0.5], [0.7, 0.3], 'the answer is 13'),
      'It looks 80% at the value 5 and 20% at the value 15. What is the result?', '7', '0.8 × 5 + 0.2 × 15 = 4 + 3.', ['10', 'That is the plain mean. The shares are not equal.'], ['5', 'Only if it looked at the 5 alone.']),
    twelve: deep('One formula', 'Stack the queries, keys and values as matrices. Multiply queries by the transposed keys, divide by the root of the key length, apply softmax to each row, and multiply by the values. That is all of attention. Dividing keeps the scores from growing with the length.', show('attention', 'queries meet keys'),
      '6 queries meet 9 keys, each of length 32. What is the size of the table of scores?', '6 × 9', '(6 × 32) times (32 × 9).', ['32 × 32', 'The inner size vanishes.'], ['6 × 32', 'That is the matrix of the queries.']),
  },
  maze: {
    ten: deep('The value shrinks by powers', 'With patience of nine tenths, the goal is worth nought point nine after one step back, and nought point eight one after two. After n steps it is nought point nine to the power of n. This is a geometric sequence, the same as with compound interest, but shrinking.', bars(['1 step', '5 steps', '10 steps', '20 steps'], [0, 0, 0, 0], [0.9, 0.59, 0.35, 0.12], 'powers of 0.9'),
      'Patience is 0.8 and the goal is worth 1. What is it worth three moves back, leaving out the cost of moving?', '0.512', '0.8 × 0.8 × 0.8.', ['0.4', 'That takes away 0.2 three times. It is a power.'], ['2.4', 'That multiplies 0.8 by 3.']),
    twelve: deep('The Bellman equation', 'The best value of a square equals the best, over all moves, of the reward plus patience times the value of the next square. Each side contains the unknown values, so it is a system of equations. Learning moves every note a little towards the right side, until both sides agree.', { kind: 'flow', boxes: ['value', 'reward', 'next value'], backwards: true, note: 'each value rests on the next' },
      'Old note 2, reward 1, patience 0.9, best next note 5, learning rate 0.5. What is the new note?', '3.75', 'The target is 1 + 0.9 × 5 = 5.5, and halfway from 2 to 5.5 is 3.75.', ['5.5', 'That is the target. The rate goes only half the way.'], ['7.5', 'The old note is not added to the target.']),
  },
  river: {
    ten: deep('A puzzle is a graph', 'Draw a point for every safe position and a line for every crossing between two of them. The puzzle is now a graph with ten points. To solve it means to find the shortest path from the start to the goal, and it has seven lines.', show('river', 'ten points, joined by crossings'),
      'Farmer, wolf, goat and cabbage are each on one of two banks. How many positions are there, safe or not?', '16', '2 × 2 × 2 × 2. Ten of them are safe.', ['8', 'Each has two choices, so multiply 2 four times.'], ['10', 'Those are only the safe ones.']),
    twelve: deep('States, actions, rewards', 'Write down the states, the actions, the reward and how one state leads to the next, and you have a Markov decision process. Markov means that the present state is all you need, not how you got there. The river and chess fit this. Poker does not, because you cannot see everything.', flow(['state', 'action', 'reward', 'state'], 'the present is enough'),
      'What does the Markov property say?', 'The next step depends only on the present state', 'The way that led there adds nothing.', ['Every state has the same reward', 'Rewards may differ from state to state.'], ['The past decides everything', 'It is just the opposite.']),
  },
  hanoi: {
    ten: deep('Proving the shortest way', 'To move the largest disc, all others must first stand on the third peg, and afterwards move back onto it. So the moves for n discs are twice the moves for one less, plus one. That gives two to the power of n, minus one, and no way can be shorter.', bars(['3 discs', '4 discs', '5 discs', '6 discs'], [0, 0, 0, 0], [0.11, 0.24, 0.49, 1], '7, 15, 31, 63'),
      'How many moves does a tower of 10 discs need at least?', '1023', '2¹⁰ - 1.', ['100', 'It is a power of 2, not a square.'], ['1024', 'Take away 1.']),
    twelve: deep('Proof by induction', 'Say f of n is two to the n minus one. For one disc it is one, which is right. If it holds for n, then twice that plus one gives two to the n plus one, minus one. So it holds for all n. A network that finds the rule has found something that this proof covers for every size.', flow(['n is 1', 'n', 'n plus 1', 'all n'], 'one step carries all'),
      'f(1) = 1 and f(n + 1) = 2 f(n) + 1. What is f(7)?', '127', 'f(n) = 2ⁿ - 1, so 128 - 1.', ['63', 'That is f(6).'], ['128', 'Take away 1.']),
  },
  gan: {
    ten: deep('When the detective can only guess', 'If the fakes are perfect, the detective can do no better than toss a coin. It is right half of the time. So a score of fifty percent for the detective is the goal of the forger, not a sign that something is broken.', bars(['at the start', 'later', 'perfect fakes'], [0.5, 0.5, 0.5], [0.98, 0.7, 0.5], 'how often the detective is right'),
      'Half of the dots are fakes, and they are perfect. How often is the detective right on average?', '50%', 'Any rule it follows is as good as a coin.', ['0%', 'Even a coin is right half of the time.'], ['100%', 'It cannot see any difference.']),
    twelve: deep('A minimax game', 'One quantity, two players. The detective turns its weights to make it larger, the forger turns its own to make it smaller. The solution is a saddle point, not a lowest point. That is why gradient steps may circle around it and never arrive.', { kind: 'dots', dots: [[0, 0]], movers: [[[-0.8, 0], [0, 0.7], 0], [[0.8, 0], [0, -0.7], 1]], note: 'round and round the saddle' },
      'On f(x, y) = x y, x is changed to make f smaller and y to make it larger. Where is the balance?', 'At (0, 0), but small steps circle around it', 'It is a saddle point. The steps push sideways, not inwards.', ['At (1, 1)', 'There both players still want to move.'], ['There is none', 'At (0, 0) both derivatives are 0.']),
  },
  tokens: {
    ten: deep('Fewer pieces, larger list', 'Each join makes the text shorter and the list of pieces longer by one. With a thousand joins on top of a hundred signs, the list has eleven hundred entries. More pieces mean fewer steps to read, but also more numbers to choose from at every step.', bars(['length of the text', 'size of the list'], [1, 0.1], [0.3, 0.9], 'one falls, the other grows'),
      'A text has 60 signs of 30 kinds. After 20 joins it has 25 pieces. How long can the list be at most?', '50', '30 kinds, and one new entry for each join.', ['25', 'That is the length of the text.'], ['80', 'The kinds count, not the signs in the text.']),
    twelve: deep('Bits and surprise', 'The information in an event is minus the base two logarithm of its chance. A sign with chance one eighth carries three bits. Common signs carry little, rare ones much. Good pieces are used about equally often, so that none of them is wasted.', bars(['chance 1/2', 'chance 1/4', 'chance 1/8'], [0, 0, 0], [0.33, 0.67, 1], '1, 2 and 3 bits'),
      'A token has the chance 1/16. How many bits of information does it carry?', '4', '-log₂(1/16) = 4.', ['16', 'Take the logarithm to base 2.'], ['0.0625', 'That is the chance itself.']),
  },
  nextword: {
    ten: deep('Drawing by chance', 'Milk has the chance nought point six, water nought point three and tea nought point one. Draw a number between nought and one. Below nought point six it is milk, below nought point nine it is water, else tea. So the likeliest word comes most often, but not always.', bars(['milk', 'water', 'tea'], [0.33, 0.33, 0.33], [0.6, 0.3, 0.1], 'the chances for the next word'),
      'Chances: milk 0.6, water 0.3, tea 0.1. The number drawn is 0.85. Which word comes?', 'Water', '0.85 lies between 0.6 and 0.9.', ['Milk', 'Then it would have to be below 0.6.'], ['Tea', 'Tea begins at 0.9.']),
    twelve: deep('What temperature does', 'The scores are divided by the temperature before e is raised to them. A small temperature makes the differences large, and the best word takes nearly all. A large one makes them small, and all words come close together. At one the chances stay as they were learned.', bars(['likeliest word, cold', 'likeliest word, warm', 'likeliest word, hot'], [0.5, 0.5, 0.5], [0.98, 0.6, 0.25], 'its share'),
      'Two words have scores 2 and 0. The temperature is 2. What is the ratio of their chances?', 'e to 1', 'The scores become 1 and 0, and e¹ / e⁰ = e.', ['e² to 1', 'That is the ratio at temperature 1.'], ['2 to 1', 'The scores are exponents.']),
  },
  rag: {
    ten: deep('Two ways to be wrong', 'Of five notes that were fetched, four fit. That is a precision of eighty percent. But the library had eight that fit, so only half were found. That is a recall of fifty percent. Fetching more raises the second and usually lowers the first.', bars(['precision', 'recall'], [0, 0], [0.8, 0.5], 'fits, and found'),
      '10 notes are fetched, 6 of them fit, and 12 in the library would fit. What is the recall?', '50%', '6 of the 12 were found.', ['60%', 'That is the precision, 6 of 10.'], ['83%', 'Divide the 6 that were found by 12.']),
    twelve: deep('Searching a million notes', 'Comparing a question with every note takes time in proportion to their number. If you first sort the notes into a thousand groups and look only into the nearest few, it is hundreds of times faster. Now and then the best note is missed. That is the price of speed.', show('clusters', 'look only in the near groups'),
      '1,000,000 notes are in 1,000 equal groups. You search the 5 nearest groups. How many notes do you compare?', '5,000', '1,000 notes in each of 5 groups, and 1,000 centres on top.', ['1,000,000', 'That is without groups.'], ['5', 'Those are the groups. Each holds 1,000 notes.']),
  },
  agent: {
    ten: deep('Errors multiply', 'If each step succeeds with a chance of ninety five percent, twenty steps in a row succeed with only about thirty six percent. That is nought point nine five to the power of twenty. So long jobs need checks in between, or very reliable steps.', bars(['1 step', '5 steps', '10 steps', '20 steps'], [0, 0, 0, 0], [0.95, 0.77, 0.6, 0.36], 'all steps go well'),
      'Each step succeeds with 90%. How likely are two steps in a row to succeed?', '81%', '0.9 × 0.9.', ['90%', 'Both have to go well, so multiply.'], ['80%', 'Close, but the chances are multiplied, not subtracted.']),
    twelve: deep('Retries and expected cost', 'Suppose a step works with chance p, and you can see when it fails. Then you repeat it until it works, and on average that takes one divided by p tries. So a check turns an unreliable step into a reliable one, and the price is known.', bars(['p is 0.9', 'p is 0.5', 'p is 0.25'], [0, 0, 0], [0.28, 0.5, 1], 'tries needed on average'),
      'A step works with chance 0.2 and failures are noticed. How many tries does it take on average?', '5', '1 / 0.2.', ['2', 'That would need a chance of 0.5.'], ['80', 'It is 1 divided by the chance.']),
  },
};

module.exports = { DEEPER };
