const { Attention, TASKS } = require('../core/attention');
const { between, pick, plain, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'attention', name: 'Where to look', level: 3, kind: 'Attention',
  about: 'The idea behind every big language model: for each answer, decide which words deserve a look.',
  steps: 300, stepName: 'correction', speed: 2, markEvery: 5,
  create: (settings, seed) => new Attention(settings, seed),
  defaults: { task: 'lookup', model: 'learned', length: 5, size: 4, rate: 0.01 },
  settings: [
    { key: 'task', name: 'Choose the task', short: 'Task', options: TASKS },
    { key: 'model', name: 'How it looks', short: 'Looks', options: { learned: { name: 'Learned attention', about: 'Learns which items to look at for each question.' }, even: { name: 'Everything equally', about: 'Cannot choose. It mixes all items together, which is the rival to beat.' } } },
    { key: 'length', name: 'Items to look at', short: 'Items', values: [3, 5, 8], help: 'The longer the row, the more there is to choose from.' },
    { key: 'size', name: 'Numbers in a query and a key', short: 'Numbers', values: [1, 2, 4, 8], help: 'How precisely a question can say what it is looking for.' },
    { key: 'rate', name: 'Learning rate', values: [0.001, 0.003, 0.01, 0.03, 0.1], help: 'How far each correction moves queries and keys.' },
  ],
  measures: [
    { key: 'right', name: 'Right answers', main: true, better: 'high', format: percent, share: (v) => v, about: 'The share of right answers on 100 fixed test rows. There are 8 different numbers, so a blind guess scores about 12%.' },
    { key: 'sure', name: 'Attention on the right answer', better: 'high', format: percent, share: (v) => v, about: 'How much of its look goes to items that hold the right number. This tells you if it is right for a good reason.' },
  ],
  status(sim, s) {
    if (s.model === 'even') return 'It looks at all items equally and can only take the most common number.';
    if (!sim.steps) return 'Its queries and keys are random, so it looks in the wrong places.';
    const { right, sure } = sim.scores();
    return `${percent(right)} of its test answers are right. On average ${percent(sure)} of its attention goes to the right number.`;
  },
  watch: 'Each row of the table is one answer to give, each column one item it may look at. The stronger the colour, the more it looks there. The shares of a row always add up to 100%. A frame marks where the right answer is.',
  diagnose(now, s, sim) {
    if (s.model === 'even') return { name: 'Cannot choose', good: false, text: 'It mixes everything, so what matters drowns in what does not. It is right only when a number happens to come up often.' };
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (now.sure > 0.9) return { name: 'Knows where to look', good: true, text: 'Nearly all of its attention goes to the right place. Nobody told it where that is. It was only given the right number.' };
    if (s.size === 1) return { name: 'Cannot tell them apart', good: false, text: 'With a single number, a query can only ask for more or for less of one thing. It can pick out the two ends, but not the items in between.' };
    return { name: 'Still learning', good: true, text: now.right > 0.9 ? 'The answers are mostly right, but it still glances elsewhere. The attention gets sharper with more training.' : 'It looks in too many places. Train for longer, or raise the learning rate a little.' };
  },
  ideas: [
    { term: 'You do not read every word equally', say: 'Ann has three apples, Ben has seven, Cem has five. How many has Ben? Your eyes jump back to Ben, and ignore the rest. Choosing what to look at is called attention.', picture: { kind: 'words', words: ['Ann', '3', 'Ben', '7', 'Cem', '5'], weights: [0.05, 0.05, 0.8, 1, 0.05, 0.05], note: 'how many has Ben?' }, see: 'Watch: this is the first task.' },
    { term: 'Queries and keys', say: 'Each question gets a query, a few numbers that say what it is looking for. Each item gets a key, a few numbers that say what it has to offer. When you ask about Ben, the fit may be nine with Ben, and one with Ann and with Cem. Where query and key fit well, that is where to look.', picture: { kind: 'flow', boxes: ['query', 'compare', 'keys', 'look here'], note: 'like a lock and its key' }, see: 'Design: change how many numbers they have.' },
    { term: 'Shares that add up to one', say: 'The fits are turned into shares that add up to a hundred percent, say five for Ann, ninety for Ben and five for Cem. More attention here means less over there. The answer is a mixture of all items, each counted by its share. Three, seven and five apples then give six point seven, close to seven.', picture: { kind: 'bars', labels: ['Ann, 3', 'Ben, 7', 'Cem, 5'], from: [0.33, 0.33, 0.33], to: [0.05, 0.9, 0.05], note: 'the shares after training' }, see: 'Watch: each row of the table adds up to 100 percent.' },
    { term: 'Learning where to look', say: 'Nobody tells it where to look. It is only told the right answer. If it looked in the wrong place, the answer was wrong, and the blame flows back to the queries and keys. Next time they fit a little better.', picture: { kind: 'flow', boxes: ['keys', 'attention', 'answer', 'error'], backwards: true, note: 'the blame moves the attention' }, see: 'Watch: play slowly and see the colours gather in the frames.' },
    { term: 'Near or far does not matter', say: 'A recurrent network reads word by word, and early words fade. Attention can look at any word directly, however long ago it was. That is why it works so well for long texts.', picture: { kind: 'words', words: ['Ben', 'has', 'many', 'words', 'later', 'he'], weights: [1, 0, 0, 0, 0, 0.5], note: 'one jump from he back to Ben' }, see: 'Design: try 8 items. It learns them just as well.' },
    { term: 'Transformers', say: 'Stack many layers of attention on top of each other, with small dense networks in between, and you have a transformer. The large language models behind chatbots are transformers with billions of weights.', picture: { kind: 'flow', boxes: ['words', 'attention', 'dense', 'attention', 'next word'], note: 'the same idea, stacked many times' }, see: 'Layer 6 shows what they do with it.' },
  ],
  notes: [
    { question: 'Does choosing help at all?', text: ['The rival mixes all items equally. Right answers on the look-up task with 5 people, middle of 10 runs:'],
      bar: 'right answers', rows: [['Everything equally', '40%, thanks to numbers that come up twice', 0.4, false], ['Learned attention, 100 corrections', '99%', 0.99, false], ['Learned attention, 300 corrections', '100%', 1, true]],
      decision: 'Attention. The rival has all the same facts in front of it. What it lacks is the choice.', tryIt: [['Everything equally', { model: 'even' }]] },
    { question: 'How many numbers does a query need?', text: ['Eight names have to be told apart. After 300 corrections, middle of 10 runs:'],
      bar: 'right answers', rows: [['1 number', '53%', 0.53, false], ['2 numbers', '94%', 0.94, false], ['4 numbers', '100%', 1, true], ['8 numbers', '100%', 1, false]],
      decision: '4. Two are enough in the end, since names can be arranged in a circle, but it takes longer to get there.', tryIt: [['Try 1 number', { size: 1 }], ['Try 2 numbers', { size: 2 }]] },
    { question: 'Which learning rate?', text: ['Attention on the right answer after 300 corrections, middle of 10 runs:'],
      bar: 'attention on the right answer', rows: [['0.001', '42%', 0.42, false], ['0.003', '71%', 0.71, false], ['0.01', '100%', 1, true], ['0.03', '100%', 1, false], ['0.1', '100%', 1, false]],
      decision: '0.01. Larger rates work too, but then it is over before you have seen it happen.', tryIt: [['Try 0.001', { rate: 0.001 }]] },
    { question: 'What was left out?', text: ['In a real transformer the items also have values, separate from their keys, there are many attentions side by side, called heads, and layers are stacked. Here the value is simply the number an item holds.'],
      decision: 'One head, one layer, nothing else. Every part you see is needed, and you can watch all of it at once.' },
  ],
  quiz: [
    q('You do not read every word equally', 'What does attention do?', 'It decides how much each item counts for the answer', 'Important items get a large share, the others a small one.', ['It deletes the unimportant items', 'They stay. They only count for little this time.'], ['It sorts the items by size', 'It weighs them. The order stays as it is.'], ['It reads the items one after another and keeps the last one', 'That is how a recurrent network works. Attention weighs all items at once.']),
    q('Queries and keys', 'What is the job of a key?', 'To say what an item has to offer', 'It is compared with the query, which says what is wanted.', ['To say what the question is looking for', 'That is the query.'], ['To hold the right answer', 'The answer is in the item itself. The key only helps to find it.'], ['To lock the item away', 'Nothing is locked. A key describes what the item offers.']),
    plain('maths', (r) => { const a = between(r, 55, 70), b = between(r, 5, 25); return q('Shares that add up to one', `Three items get attention. The first gets ${a}% and the second ${b}%. What does the third get?`, `${100 - a - b}%`, `The shares add up to 100%, so ${100 - a - b}% is left.`, [`${100 - a}%`, 'That forgets the second item.'], [`${a + b}%`, 'That is the share of the first two together.'], ['It cannot be known', 'It can. All three together make 100%.']); }),
    q('Learning where to look', 'Who tells the model where to look?', 'Nobody. It is only given the right answer', 'The blame for a wrong answer moves its queries and keys.', ['The frames in the table', 'Those are only there for you.'], ['A person marks the right item each time', 'It gets the answer, but not the place to find it.'], ['The longest item is always chosen', 'Length plays no part. It learns where to look from right answers.']),
    q('Near or far does not matter', 'Why does attention cope better with long texts than a recurrent network?', 'It can look directly at any word, however far back', 'A recurrent network has to carry everything along in its memory.', ['It reads faster than light', 'Speed is not the reason.'], ['It ignores long texts', 'It looks at all of it, and weighs each part.'], ['It remembers every text it has seen, so nothing in it is new', 'It stores no texts. It can simply look at any word directly.']),
    (r) => { const n = pick(r, [3, 4, 5]), nums = [2, 4, 6, 8, 9].slice(0, n), who = ['Ann', 'Ben', 'Cem', 'Dia', 'Eva'], k = between(r, 0, n - 1); return q('You do not read every word equally', `${nums.map((v, i) => `${who[i]} has ${v}`).join(', ')}. How many has ${who[k]}, and where did you look?`, `${nums[k]}, by looking at ${who[k]}`, 'The name in the question tells you which item matters.', [`${nums[(k + 1) % n]}, by looking at ${who[(k + 1) % n]}`, 'That item belongs to another name.'], [`${nums.reduce((s, v) => s + v)}, by looking at all of them`, 'That adds everything up. Only one item was asked for.'], ['It cannot be told from this', 'It can. Look at the right name and read the number there.']); },
    q('Transformers', 'What is a transformer made of?', 'Many layers of attention with small dense networks in between', 'The same simple parts, stacked many times.', ['One huge lookup table that holds every sentence it has ever been shown', 'It stores weights, not sentences.'], ['Only recurrent networks', 'It was invented to do without them.'], ['Only one layer of attention', 'One layer is too little. Many are stacked, with dense networks between.']),
  ],
};
