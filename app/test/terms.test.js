// Every idea that has a name among people who work with AI says that name where it is taught, next to the plain words.
const test = require('node:test');
const assert = require('node:assert/strict');
const { CONCEPTS } = require('../concepts');
const { LABS } = require('../labs');
const { PRACTICE } = require('../practice');

const NAMES = {
  basics: ['parameters', 'error', 'loss', 'generalises'],
  data: ['features', 'label', 'validation set', 'test set'],
  cleaning: ['missing|holes', 'outlier', 'data leakage', 'imbalanced'],
  project: ['baseline', 'deployed', 'drift'],
  phases: ['batch', 'iteration', 'epoch', 'loss', 'backpropagation', 'overfitting', 'underfits', 'early stopping'],
  graphs: ['overfits', 'underfits', 'confusion matrix', 'ROC curve'],
  outcomes: ['false positive', 'false negative', 'precision', 'recall', 'F1 score', 'mean absolute error'],
  trust: ['bias', 'hallucination'],
  line: ['regression', 'weight', 'bias', 'mean squared error', 'gradient descent', 'overfitting'],
  boundary: ['classification', 'decision boundary', 'hidden layer', 'activation function', 'ReLU'],
  flowers: ['features', 'softmax', 'test set', 'normalisation'],
  tree: ['decision tree', 'overfits', 'pruning', 'random forest'],
  clusters: ['unsupervised learning', 'clustering', 'centroids', 'k-means'],
  digits: ['learning rate', 'batch', 'accuracy', 'overfitting', 'confusion matrix'],
  squeeze: ['bottleneck', 'encoder', 'decoder', 'latent code', 'self supervised'],
  letters: ['recurrent network', 'overfitting'],
  meanings: ['embedding'],
  attention: ['query', 'key', 'transformer'],
  maze: ['reinforcement learning', 'Q values', 'discount'],
  chess: ['reinforcement learning', 'self play', 'experience replay'],
  gan: ['generative', 'generator', 'discriminator', 'mode collapse'],
  diffusion: ['noise', 'denoising'],
  nextword: ['language model', 'context window', 'temperature', 'hallucination'],
  prompts: ['few shot'],
  finding: ['object detection', 'non maximum suppression', 'intersection over union', 'segmentation'],
  transfer: ['transfer learning', 'frozen', 'fine-tuning', 'augmentation'],
  translate: ['encoder', 'decoder', 'attention', 'positional encoding'],
  robots: ['simulation', 'domain randomisation', 'reward hacking'],
  howtrained: ['pretraining', 'fine-tuning', 'reinforcement learning from human feedback'],
};

test('the standard name of an idea is said in the lesson that teaches it', () => {
  for (const [lesson, names] of Object.entries(NAMES)) {
    const said = CONCEPTS[lesson].map((idea) => idea.say).join(' ');
    for (const name of names) assert.match(said, new RegExp(`\\b(${name})`, 'i'), `${lesson}: ${name}`);
  }
});

test('one thing has one name: a confusion matrix is not called a table, and a fit has its standard names', () => {
  assert.doesNotMatch(JSON.stringify([CONCEPTS, LABS]) + PRACTICE.digits.map((item) => (typeof item === 'function' ? item(Math.random) : item)).map((q) => JSON.stringify(q)).join(' '), /confusion table/i);
  const { bins, facts } = LABS.phases.tasks.find((task) => task.title === 'Read the numbers');
  assert.deepEqual(bins, ['Good fit', 'Overfitting', 'Underfitting']);
  for (const bin of bins) assert.ok(facts.some((fact) => fact.startsWith(`${bin}: `)), `${bin} is explained in the lab`);
});

test('the verdict on a model that learned its examples by heart is overfitting, in every lesson', () => {
  const { readFileSync } = require('node:fs');
  for (const file of ['../core/lab', '../lessons/line', '../lessons/letters', '../lessons/squeeze', '../lessons/boundary', '../lessons/flowers']) {
    const text = readFileSync(require.resolve(file), 'utf8');
    assert.match(text, /name: 'Overfitting'/, file);
    assert.doesNotMatch(text, /name: '(Memorising|It learned your examples by heart)'/, file);
  }
});
