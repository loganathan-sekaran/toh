const { MISTAKES, Tree } = require('../core/tree');
const { PATTERNS } = require('../core/boundary');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.floor(v * 1000) / 10}%`;
module.exports = {
  key: 'tree', name: 'Deciding by questions', level: 1, kind: 'Decision tree',
  about: 'A model that you can read. It asks one question after the other, and learns which questions to ask.',
  steps: 40, stepName: 'question', most: (s) => s.questions, speed: 0, go: 'Start asking', markEvery: 1, freshData: true,
  create: (settings, seed) => new Tree(settings, seed),
  defaults: { pattern: 'ring', questions: 7, trees: 1, mistakes: 'some' },
  settings: [
    { key: 'pattern', name: 'Choose the pattern', short: 'Pattern', options: PATTERNS },
    { key: 'questions', name: 'Questions it may ask', short: 'Questions', values: [1, 3, 7, 15, 40], help: 'How many questions a tree may hold in all. It stops earlier when nothing is left to part.' },
    { key: 'trees', name: 'Trees that vote', short: 'Trees', values: [1, 5, 25], help: 'With more than one, each tree learns from a random draw of the dots, and the majority decides. That is a random forest in small.' },
    { key: 'mistakes', name: 'Wrong labels', short: 'Labels', options: MISTAKES },
  ],
  measures: [
    { key: 'unseen', name: 'Accuracy on new dots', main: true, better: 'high', format: percent, share: (v) => v, about: 'The share of 300 new dots, all with their right colour, that the tree sorts rightly. Guessing would score about 50%.' },
    { key: 'training', name: 'Accuracy on its training dots', better: 'high', format: percent, share: (v) => v, about: 'The same, for the 120 dots it learns from, wrong labels and all.' },
    { key: 'asked', name: 'Questions for one dot', better: 'low', format: (v) => v.toFixed(1), share: (v) => Math.min(1, v / 8), about: 'How many questions a dot has to answer on average before it gets its colour.' },
  ],
  status(sim, s) {
    if (!sim.steps) return 'No question has been asked yet, so every dot gets the same colour.';
    return `${sim.steps} ${sim.steps === 1 ? 'question' : 'questions'}${s.trees > 1 ? ` in each of ${s.trees} trees` : ''}. ${percent(sim.right(sim.train))} of its training dots are on the right side.${sim.finished ? ' It has finished.' : ''}`;
  },
  watch: 'Blue dots are one group and orange dots the other. The background shows what the tree says in each place. Every question cuts a field in two, straight up or straight across. Ringed dots are those it gets wrong. Below you can read the questions.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not started yet', good: true, text: 'Press Train, then come back.' };
    if (now.training - now.unseen > 0.07 && now.training > 0.95) return { name: 'Too many questions', good: false, text: 'It has asked until every wrong label was learned as well. Allow fewer questions, or let several trees vote.' };
    if (now.unseen < 0.8) return { name: 'Too few questions', good: false, text: sim.finished ? 'It has asked all it may, and the fields are still coarse. Allow more questions in Design.' : 'It has only just begun. Let it ask on.' };
    return { name: 'Healthy', good: true, text: 'Its fields follow the pattern, and new dots land on the right side.' };
  },
  ideas: [
    { term: 'Twenty questions', say: 'Think of an animal, and I ask you questions. Can it fly? Is it bigger than a dog? After a few answers I know it. A decision tree does the same. It asks one question after the other, until it is sure enough to answer.', picture: { kind: 'flow', boxes: ['can it fly?', 'is it big?', 'it is a crow'], note: 'a few answers are enough' }, see: 'Watch: the questions stand below the picture.' },
    { term: 'One number, one question', say: 'Each question is about one number only, such as whether the petal is longer than two centimetres. The answer is yes or no, and each answer leads to the next question. At the end of every way stands an answer.', picture: { kind: 'flow', boxes: ['longer than 2?', 'wider than 1?', 'answer'], note: 'one number at a time' }, see: 'Watch: every cut goes straight up or straight across.' },
    { term: 'Which question comes first?', say: 'Nobody writes the questions. The tree tries every possible one, and takes the one that parts the groups best. Is the petal longer than two centimetres? That puts all fifty flowers of one kind on one side. Then it looks at each side again, and finds the best question for it. So it grows from the top down.', picture: { kind: 'bars', labels: ['question A', 'question B', 'question C'], from: [0.05, 0.05, 0.05], to: [0.2, 0.85, 0.4], note: 'how well each one parts the groups' }, see: 'Watch: One step adds a single question.' },
    { term: 'A model you can read', say: 'You can follow a tree with your finger and say why it answered so. With a neural network that is hardly possible. That is why banks and doctors often like trees, because they must be able to give a reason.', picture: { kind: 'flow', boxes: ['income?', 'years at work?', 'yes, because'], note: 'every answer comes with its reasons' }, see: 'Watch: read the way of one dot aloud.' },
    { term: 'Asking too much', say: 'A tree that may ask as much as it likes goes on until every example has its own little field. Then it overfits, and has learned the mistakes in the data as well. It may know all hundred old examples, but get only eighty of a hundred new ones right. So one stops it early, or cuts it back, which is called pruning.', picture: { kind: 'bars', labels: ['7 questions', '40 questions'], from: [0.1, 0.1], to: [0.95, 0.88], note: 'accuracy on new dots' }, see: 'Design: allow it forty questions.' },
    { term: 'A forest votes', say: 'One tree is easily led astray. So let many trees grow, each from a different draw of the examples, and let them vote. If seven of ten trees say yes, the answer is yes. Their mistakes differ, and the majority is often right. This is called a random forest.', picture: { kind: 'cards', count: 9, note: 'many trees, one vote each' }, see: 'Design: let 25 trees vote.' },
    { term: 'Where trees are at home', say: 'Tables are the home of trees. For lists of customers, houses or patients they are often as good as a neural network or better, and they learn in seconds. For photos, sound and long texts, networks are the better choice.', picture: { kind: 'flow', boxes: ['table: trees', 'photo: network', 'text: network'], note: 'choose by the kind of data' }, see: 'Test yourself in the Quiz.' },
  ],
  notes: [
    { question: 'How many questions?', text: ['One label in ten is wrong here, as it may be in real data. A ring, the middle of 21 runs, on new dots with their right colours:'],
      bar: 'accuracy on new dots', rows: [['1 question', '68%', 0.68, false], ['3 questions', '92%', 0.927, false], ['7 questions', '95%', 0.95, true], ['15 questions', '91%', 0.91, false], ['40 questions', '88%, with 100% on its own dots', 0.883, false]],
      decision: '7. After that it learns the wrong labels, and new dots pay for it.', tryIt: [['Try 40 questions', { questions: 40 }], ['Try 1 question', { questions: 1 }]] },
    { question: 'One tree or a forest?', text: ['Here every tree may ask 40 questions, which is far too many for one. The middle of 21 runs, and the worst:'],
      bar: 'accuracy on new dots', rows: [['1 tree', '88%, worst 75%', 0.883, false], ['5 trees', '91%, worst 85%', 0.913, false], ['25 trees', '93%, worst 84%', 0.93, false]],
      decision: 'One tree, because you can read it. When only the score counts, take the forest.', tryIt: [['Try 25 trees', { trees: 25, questions: 40 }]] },
    { question: 'Is a tree good at every pattern?', text: ['Its cuts go straight up or straight across. Opposite corners are hard for it, because no first question helps: each half stays as mixed as before. So the first cut is nearly a matter of luck.'],
      decision: 'The ring. It shows how straight cuts can still close in a round shape.', tryIt: [['Try the corners', { pattern: 'corners' }], ['Try the spirals', { pattern: 'spiral', questions: 15 }]] },
  ],
  quiz: [
    q('Twenty questions', 'How does a decision tree come to its answer?', 'By asking one question after the other', 'Each answer leads to the next question, and at the end stands the result.', ['By adding up all the numbers and looking at the sum', 'That is how a neuron works.'], ['By looking for the most similar example it has stored', 'A tree keeps questions, not examples.'], ['By tossing a coin', 'Then it would not have to learn anything.']),
    q('One number, one question', 'Which of these can be a question of such a tree?', 'Is the house older than 30 years?', 'It asks about one number, and the answer is yes or no.', ['How do you like the house?', 'There is no number in it, and no yes or no.'], ['Is the age plus twice the size, minus the number of rooms, above 90?', 'Each question looks at one number only.'], ['What does the house cost?', 'That is what the tree shall find out.']),
    q('Which question comes first?', 'Who chooses the questions?', 'The tree itself, by trying them on the examples', 'It takes the one that parts the groups best.', ['A person writes them down', 'Then it would be a program with fixed rules.'], ['The first example that comes in decides them all', 'It looks at all its examples.'], ['They are drawn at random and never changed', 'Random questions would part the groups badly.']),
    q('A model you can read', 'Why does a bank often prefer a tree when it refuses a loan?', 'It can say which answers led to the refusal', 'The way through the tree is the reason.', ['A tree is always right', 'It makes mistakes like every model.'], ['A tree needs no examples', 'It learns from examples, too.'], ['Customers cannot understand it, so nobody complains', 'It is the other way round: it can be explained.']),
    q('Asking too much', 'A tree is right for all of its training examples, but only for 88% of new ones. What helps?', 'Allowing it fewer questions', 'It learned single examples by heart, mistakes and all.', ['Allowing it more questions', 'Then it learns even more by heart.'], ['Testing it on the training examples only', 'That hides the trouble and does not mend it.'], ['Asking all the questions in the opposite order', 'The order is not the trouble. There are too many.']),
    q('A forest votes', 'Why do the trees of a forest each get a different draw of the examples?', 'So that they do not all make the same mistakes', 'Only then does a vote help.', ['So that each of them has less work to do', 'The work is not the reason.'], ['Because there are never enough examples for two trees', 'They could share the same ones. But then they would all be alike.'], ['So that nobody can read them', 'That is a price of the forest, not its aim.']),
    q('Where trees are at home', 'You have a table of patients with age, weight and blood values. What do you try first?', 'Trees, because this is a table', 'They learn quickly there, and are hard to beat.', ['A network for pictures', 'There is no picture here.'], ['A chatbot, which you ask about each of the patients', 'It was not trained on this table.'], ['Nothing, a table cannot be learned from', 'Tables are among the best data there is.']),
    (r) => { const n = between(r, 7, 15), k = Math.floor(n / 2) + 1 + between(r, 0, Math.floor(n / 2) - 1); return q('A forest votes', `${n % 2 ? n : n + 1} trees vote. ${k} say yes. What is the answer of the forest?`, k > (n % 2 ? n : n + 1) / 2 ? 'Yes' : 'No', 'The majority decides.', [k > (n % 2 ? n : n + 1) / 2 ? 'No' : 'Yes', 'Count the votes: the larger side wins.'], ['It cannot decide', 'The number of trees is odd, so one side always wins.'], ['The answer of the first tree', 'Every tree has one vote, and the first has no more than that.']); },
  ],
};
