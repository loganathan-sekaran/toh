// What the model is, explained before it is trained: one page for each term, in the order in which a number goes
// through it. `lit` names the parts of the picture that are meant, the others fade. `part` is how far the sums are.
module.exports = [
  { role: 'model', name: 'The model', lit: ['input', 'weight', 'base', 'heart', 'output'], part: -1,
    say: 'This model guesses the price of a house from its size. It is a single neuron, the smallest piece of a neural network. First we look at each part of it. After that, we train it.' },
  { role: 'input', name: 'Input', lit: ['input'], part: 0,
    say: 'The input is what the model is told. Here it is one number, the size of a house. This house has a size of 2.02, which means 202 square metres. Larger models get many inputs, such as rooms and age.' },
  { role: 'learned', name: 'Weight', lit: ['input', 'weight', 'heart'], part: 1,
    say: 'The input is multiplied by the weight. The weight says how much the input counts: here, how much more a house costs when it is larger. It is one of the two numbers that the model learns.' },
  { role: 'learned', name: 'Bias', lit: ['one', 'base', 'heart'], part: 2,
    say: 'The bias, or base, is added in any case, whatever the size is. You can think of it as the price of the ground, before a single square metre is built. It is the second number that the model learns.' },
  { role: 'output', name: 'Output', lit: ['input', 'weight', 'one', 'base', 'heart', 'output'], part: 2,
    say: 'The output is the answer of the model, its guess. Output = input × weight + bias. Here that is 2.02 × 0.45 + 0.26 = 1.17, so it guesses 117 thousand. Going from input to output is called the forward pass.' },
  { role: 'truth', name: 'Real price', lit: ['output', 'truth'], part: 3, hide: ['error'],
    say: 'For training we need houses that were sold already, so that the right answer is known. This one was sold for 3.19, which is 319 thousand. Such a right answer is called the label or the target.' },
  { role: 'error', name: 'Error', lit: ['output', 'truth', 'error'], part: 3,
    say: 'The error says how far off the guess was. Error = output - real price. Here that is 1.17 - 3.19 = -2.02. The minus means that the guess was too low. Training has one goal: to make the errors of all houses small.' },
  { role: 'back', name: 'Backpropagation', lit: ['error', 'back', 'weight', 'base', 'heart', 'input', 'one'], part: 4,
    say: 'Now the error goes back the way it came, and each number gets its share of the blame. For the weight that is error × input, because a large input made it count more. For the bias it is the error itself. This share is called the gradient.' },
  { role: 'rate', name: 'Learning rate', lit: ['weight', 'base', 'heart'], part: 6, rates: true,
    say: 'The gradient says which way to go, and the learning rate says how far. New weight = weight - learning rate × gradient. Too small, and it takes for ever. Too large, and it jumps over the best place, further each time.' },
  { role: 'round', name: 'One round', lit: ['input', 'weight', 'one', 'base', 'heart', 'output', 'truth', 'error'], part: 6,
    say: 'Guess, compare, go back, change: that is one correction. It is made from the average of all 30 houses. Then the next one begins with the new numbers. After many rounds the line passes close to the houses, and the model has learned.' },
];
