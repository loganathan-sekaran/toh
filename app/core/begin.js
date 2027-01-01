// What a model is before its training, and what the training made of it. Shown by Begin.js, in front of the first training and
// after it. Everything in here comes from a real model, as it stands at its start:
//   task, learns   what it will learn, and what changes in it for that
//   start          where its numbers begin, and why there. `numbers` gives some of the real ones
//   change         how one of them is moved. `first` makes the first correction and gives the sum for one weight
//   ask            a few questions, the same before and after: [{ ask, says, truth, right }], `right` is null where nobody can know
// Asking never changes a model: test/begin.test.js checks that.
const { BY_KEY } = require('../lessons');
const { GAMES } = require('../games');
const { KINDS: FLOWERS } = require('./flowers');
const { NAMES: PEOPLE } = require('./attention');
const { KINDS: WORDS } = require('./meanings');
const { LETTERS } = require('./letters');
const { NAMES: WAYS, WAYS: MOVES } = require('./maze');
const { TASKS } = require('./agent');
const { QUESTIONS } = require('./rag');
const { Learner, seededRandom } = require('./learner');
const { MODELS: PLAYERS } = require('./models');
const { ALL } = require('./digit-pictures');
const { MODELS: READERS, best, shift } = require('./digits');
const { highest } = require('./nn');

const percent = (v) => `${Math.round(100 * v)}%`, money = (v) => (Math.abs(v) < 0.005 ? 'nothing' : Math.abs(v) < 1e3 ? `${Math.round(100 * v)} thousand` : 'far too much');
const largest = (list) => { let at = 0; for (let i = 1; i < list.length; i++) if (Math.abs(list[i]) > Math.abs(list[at])) at = i; return at; };
const row = (ask, says, truth, right, more) => ({ ask, says, truth, right, ...more });

// ---- the first correction of one weight: { before, slope, size, rate, after, way }
// Plain gradient descent leaves the slope in the difference. Adam and its relatives keep it in their running averages.
const plain = (rate, before, after) => { const at = largest(after.map((v, i) => v - before[i])); return { way: 'plain', rate, before: before[at], slope: (before[at] - after[at]) / rate, after: after[at] }; };
const withPlain = (rate, weights, step) => { const before = Array.from(weights()); step(); return plain(rate, before, Array.from(weights())); };
const withAdam = (rate, weights, step, averages, keeps = 0.9) => {
  const before = Array.from(weights()); step();
  const at = largest(averages()), slope = averages()[at] / (1 - keeps);
  return { way: 'adam', rate, before: before[at], slope, size: Math.abs(slope), after: weights()[at] };
};
const withPace = (rate, weights, step, squares) => {
  const before = Array.from(weights()); step();
  const at = largest(squares()), size = Math.sqrt(squares()[at]), after = weights()[at];
  return { way: 'pace', rate, before: before[at], slope: Math.sign(before[at] - after) * Math.sqrt(squares()[at] / 0.05), size, after };
};
const ofNet = (pick = (sim) => sim.net, keeps) => ({
  numbers: (sim) => ({ weights: Array.from(pick(sim).layers[0].w.slice(0, 6)), biases: Array.from(pick(sim).layers[0].b.slice(0, 3)) }),
  first: (sim, rate) => { const net = pick(sim); return withAdam(rate, () => net.layers[0].w, () => sim.step(), () => net.memory[0].w1, keeps); },
});

// ---- the questions
const where = ([x, y]) => `${y > 0.15 ? 'upper' : y < -0.15 ? 'lower' : 'middle'} ${x > 0.15 ? 'right' : x < -0.15 ? 'left' : 'centre'}`;
const dots = (sim) => sim.unseen.slice(0, 4).map((e) => { const p = sim.predict(e.x), says = p > 0.5 ? 1 : 0, name = ['blue', 'orange']; return row(`A new dot, ${where(e.x)}`, `${name[says]}, ${percent(says ? p : 1 - p)} sure`, name[e.label], says === e.label); });
const crowd = (near, covered) => [row('Make dots that look real', `${percent(near)} lie in the right places`, 'nearly all', near >= 0.6), row('Reach every part of the real shape', `${percent(covered)} of it`, 'nearly all', covered >= 0.6)];
const near = (list, others) => list.filter((a) => others.some((b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.12)).length / list.length;
const play = (positions) => ({ game, learner }) => positions.map(([name, position]) => {
  const { puzzle, fewest, moveName } = GAMES[game], good = puzzle.moves.map((_, m) => m).filter((m) => { const next = puzzle.play(position, m); return next && fewest(next) === fewest(position) - 1; });
  const move = learner.network.ranked(position)[0], legal = !!puzzle.play(position, move);
  return row(name, `${moveName(move)}${legal ? '' : ', which is not allowed'}`, good.map(moveName).join(' or '), good.includes(move));
});

const SEED = { digits: 1, hanoi: 7, river: 7 }; // what these two screens start with. The others start with 1 as well
const puzzle = (game) => ({
  make: (settings = {}, seed = 7) => { const s = { model: 'reader', rate: 0.01, curiosity: 0.1, practiceMoves: 120, notes: 16, ...settings }; return { game, learner: new Learner(GAMES[game].puzzle, { ...s, seed, createNetwork: (p, random) => PLAYERS[s.model].create(p, random, s) }) }; },
  numbers: ({ learner }) => ({ weights: Array.from(learner.network.answer.slice(0, 6)) }),
  first: ({ learner }, rate) => { learner.practice(game === 'hanoi' ? 2 : 4); return withAdam(rate, () => learner.network.answer, () => learner.study(1), () => learner.network.adam[1].m); },
});

const UNITS = 'If all weights began at the same number, all units would get the same correction every time and stay copies of each other. With random numbers each one starts in a place of its own.';
const ADAM = 'This lesson uses a method called Adam. It divides the gradient by the size that it usually has, so that each weight finds its own pace. In the very first correction that always gives 1 or -1.';
const PACE = 'The gradient is first divided by a running average of its own size. So each number finds its own pace. This method is called RMSProp, and it is a part of Adam.';
const PLAIN = 'This is plain gradient descent: the new weight is the old weight minus the learning rate times the gradient. The gradient comes from backpropagation, and says how the error changes when the weight goes up.';

const BEGIN = {
  line: {
    task: 'It will learn to tell the price of a house from its size.', learns: 'For that it has to find two numbers: the weight, which is the price of more space, and the bias, which is the price of the ground.',
    start: 'The weight and the bias both begin at 0, so at first every house costs nothing. With a single neuron that is fine. Larger networks need random starting weights, as you will see in the next lessons.',
    change: `${PLAIN} It is the average over all 30 houses.`,
    numbers: (sim) => ({ weights: [sim.w], biases: [sim.b] }), first: (sim, rate) => { const r = sim.look(); return { way: 'plain', rate, before: r.w, slope: r.slope.w, after: r.after.w }; },
    ask: (sim) => [1, 1.5, 2.2].map((x) => { const truth = 1.2 * x + 0.8, says = sim.predict(x); return row(`A house of ${Math.round(100 * x)} square metres`, money(says), `about ${money(truth)}`, Math.abs(says - truth) < 0.35); }),
  },
  boundary: {
    task: 'It will learn to tell for each place whether a dot there is blue or orange.', learns: 'For that its 17 weights and biases have to bend a border around the two groups.',
    start: `The weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: ADAM, ...ofNet(), ask: dots,
  },
  flowers: {
    task: 'It will learn to name the kind of an iris from the size of its petals.', learns: 'For that it has to find nine numbers, which say how much a long or a wide petal speaks for each kind.',
    start: 'The weights begin as small random numbers, and the biases at 0. With a single layer, zeros would do as well. Random is the habit, because a network with more layers cannot learn without it.', change: ADAM, ...ofNet(),
    ask: (sim) => FLOWERS.map((name, kind) => { const e = sim.unseen.find((flower) => flower.label === kind), p = sim.predict(e.x), says = highest(p); return row(`A petal of ${e.cm[2]} by ${e.cm[3]} cm`, `${FLOWERS[says]}, ${percent(p[says])} sure`, name, says === kind); }),
  },
  tree: {
    task: 'It will learn to tell for each place whether a dot there is blue or orange.', learns: 'For that it has to find good questions, such as "Is it left of 0.4?", and the best order to ask them in.',
    start: 'A tree has no weights, so there is nothing to set at random. It begins without a single question, and gives every dot the same colour.', change: 'For each correction a network moves all of its weights a little. A tree instead tries every possible question, keeps the one that parts the colours best, and never changes it again.', ask: dots,
  },
  clusters: {
    task: 'It will learn to put shoppers who are alike into one group.', learns: 'For that it has to find where the middle of each group lies. Nobody tells it the groups.',
    start: 'Each centre begins on a dot that is picked at random. Where they begin can decide which groups are found. That is why the same data can end differently with new luck.', change: 'There is no gradient and no learning rate. Every dot joins its nearest centre, and then each centre moves to the average place of its dots. For two dots at 0.2 and 0.6 that is 0.4.', button: 'Ask it before it starts',
    numbers: (sim) => ({ weights: sim.centres.flat().slice(0, 6), name: 'The first centres, across and up' }),
    ask: (sim) => { const g = sim.settings.groups; return [[0, g, 'Two shoppers who are alike'], [1, 1 + g, 'Two others who are alike'], [2, 3 % g, 'Two who are very different']].map(([a, b, name]) => { const no = sim.belongs[a] < 0, same = sim.belongs[a] === sim.belongs[b], alike = sim.points[a].hidden === sim.points[b].hidden; return row(name, no ? 'no groups yet' : same ? 'one group' : 'two groups', alike ? 'one group' : 'two groups', !no && same === alike); }); },
  },
  digits: {
    task: 'It will learn to read handwritten digits.', learns: 'For that its 610 numbers have to turn into small patterns, such as strokes and corners, and into what these say about each digit.',
    start: `The weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: `${PLAIN} It is the average over 16 pictures.`,
    make: (settings = {}, seed = 1) => { const random = seededRandom(seed), model = READERS[settings.model || 'conv'].create(random); return { model, random }; },
    numbers: ({ model }) => ({ weights: Array.from(model.kernel.slice(0, 6)), biases: Array.from(model.kernelBias.slice(0, 3)) }),
    first: ({ model, random }, rate) => withPlain(rate, () => model.out, () => model.learn(Array.from({ length: 16 }, () => ALL[Math.floor(random() * 1200)]), rate)),
    ask: ({ model }) => [3, 7, 0].map((label) => { const e = ALL.slice(1200, 1500).find((picture) => picture.label === label), { p } = model.forward(shift(e.x, 0, 0)), says = best(p); return row(`This picture of a ${label}`, `a ${says}, ${percent(p[says])} sure`, `a ${label}`, says === label, { pixels: e.x }); }),
  },
  squeeze: {
    task: 'It will learn to rebuild a picture from only two numbers.', learns: 'For that its first half has to learn what to write down about a digit, and its second half how to draw the digit from that.',
    start: `The weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: ADAM, ...ofNet(),
    ask: (sim) => [0, 1, 2].filter((d) => d < sim.settings.digits).map((label) => { const e = sim.unseen.find((picture) => picture.label === label), { picture } = sim.rebuild(e.x), off = sim.miss(e.x, picture); return row(`Rebuild this ${label}`, `${percent(off)} off in each dot`, 'as little as possible', off < 0.9 * sim.miss(e.x, sim.average), { pixels: e.x, made: picture }); }),
  },
  letters: {
    task: 'It will learn to guess the next letter of a word.', learns: 'For that its 1,923 weights have to learn which letters follow each other, and what is worth remembering from the start of a word.',
    start: `The weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: ADAM,
    numbers: (sim) => ({ weights: Array.from(sim.w.x.slice(27, 33)), biases: Array.from(sim.w.b.slice(0, 3)) }), first: (sim, rate) => withAdam(rate, () => sim.w.y, () => sim.step(), () => sim.m.y[0]),
    ask: (sim) => sim.unseen.slice(0, 3).map((word) => { const start = word.slice(0, -1), p = Array.from(sim.read(`.${start}`).pop().p), says = highest(p), truth = word[word.length - 1]; return row(`What comes after "${start}"?`, `${says ? LETTERS[says] : 'the end'}, ${percent(p[says])} sure`, truth, LETTERS[says] === truth); }),
  },
  meanings: {
    task: 'It will learn to place words on a map, so that words of one kind lie together.', learns: 'For that it has to find a place for every word, only from the words that stand around it.',
    start: 'Every word begins at a random place close to the middle. If all began at exactly 0, nothing would ever move: the pull on a word depends on where the other words are.', change: PACE,
    numbers: (sim) => ({ weights: Array.from(sim.place.slice(0, 6)), name: 'The first places, across and up' }), first: (sim, rate) => withPace(rate, () => sim.place, () => sim.step(), () => sim.m[0]),
    ask: (sim) => [['cat', 'animals', 'an animal'], ['bus', 'vehicles', 'a vehicle'], ['soup', 'food', 'food']].map(([word, kind, name]) => { const [one] = sim.nearest(word, 1); return row(`Which word is closest to "${word}"?`, one.word, name, WORDS[kind].words.includes(one.word)); }),
  },
  mood: {
    task: 'It will learn to tell whether a sentence is happy or sad.', learns: 'For that it has to find a weight for every word: above zero for happy ones, below zero for sad ones.',
    start: 'Every word weight and the bias begin at 0, so no word says anything yet and each sentence is a coin toss. With a single layer that is fine, because each word gets a correction of its own.', change: `${PLAIN} It is the average over 8 sentences.`,
    numbers: () => ({ weights: [0, 0, 0], biases: [0] }), first: (sim, rate) => { sim.step(); const after = Object.values(sim.weight); return plain(rate, after.map(() => 0), after); },
    ask: (sim) => [['the film was lovely', 1], ['what a boring book', 0], ['the food was not good', 0]].map(([text, label]) => { const { p } = sim.read(text), says = p > 0.5 ? 1 : 0, name = ['sad', 'happy'], none = Math.abs(p - 0.5) < 0.005; return row(`"${text}"`, none ? 'no idea, 50% each' : `${name[says]}, ${percent(says ? p : 1 - p)} sure`, name[label], !none && says === label); }),
  },
  attention: {
    task: 'It will learn to look at the right person when it is asked for a number.', learns: 'For that the query and the key of each name have to find each other. Nobody tells it where to look, only which number was right.',
    start: 'Queries and keys begin as small random numbers. If all were 0, nothing would ever move: the correction of a query is multiplied by the keys, and the other way round.', change: PACE,
    numbers: (sim) => ({ weights: Array.from(sim.q.slice(0, 6)), name: 'The first numbers in its queries' }), first: (sim, rate) => withPace(rate, () => sim.q, () => sim.step(), () => sim.m[0]),
    ask: (sim) => sim.tests.slice(0, 3).map((e) => { const says = e.asks.map((ask) => highest(sim.look(e, ask).p) + 1).join(' '), truth = e.wants.map((v) => v + 1).join(' '), given = e.digits.map((v) => v + 1); return row(sim.settings.task === 'lookup' ? `${e.keys.map((who, i) => `${PEOPLE[who]} ${given[i]}`).join(', ')}. What has ${PEOPLE[e.asks[0]]}?` : `${given.join(' ')}. Say it ${sim.settings.task === 'copy' ? 'again' : 'backwards'}.`, says, truth, says === truth); }),
  },
  maze: {
    task: 'It will learn to find the shortest way to the goal.', learns: 'For that it has to fill a table of 256 numbers: how good each move is in each square. Nobody tells it the way.',
    start: 'All 256 numbers begin at 0, so no way looks better than another, and it walks about by chance. The first goal that it finds by luck gives it something to go by.', change: 'There is no gradient here. This is Q-learning: the new number is the old one plus the learning rate times the surprise. The surprise is what the move brought, minus what it had expected.',
    numbers: (sim) => ({ weights: [...sim.q[0], ...sim.q[1]].slice(0, 6), name: 'The first numbers in its table' }), first: (sim, rate) => { sim.step(); const { before, way, worth, after } = sim.note; return { way: 'surprise', rate, before: before[way], slope: worth - before[way], after }; },
    ask: (sim) => { const { moves, path } = sim.follow(), q = sim.q[sim.start[0] * 8 + sim.start[1]], blank = q.every((v) => v === 0), way = highest(q), from = (at) => { const far = new Map([[sim.goal.join(), 0]]), queue = [sim.goal]; while (queue.length) { const here = queue.shift(); for (const [i, j] of MOVES) { const to = [here[0] + i, here[1] + j]; if (!'#P'.includes(sim.what(to)) && !far.has(to.join())) { far.set(to.join(), far.get(here.join()) + 1); queue.push(to); } } } return far.get(at.join()); };
      const good = MOVES.map((m, k) => k).filter((k) => from([sim.start[0] + MOVES[k][0], sim.start[1] + MOVES[k][1]]) === sim.shortest - 1);
      return [row('Which way first, from the start?', blank ? 'no idea' : WAYS[way], good.map((k) => WAYS[k]).join(' or '), !blank && (good.includes(way) || moves !== null)), row('How do you get to the goal?', moves === null ? 'it does not arrive' : `in ${path.length - 1} moves`, `in ${sim.shortest} moves`, moves === sim.shortest)]; },
  },
  river: {
    ...puzzle('river'), task: 'It will learn to bring the farmer, the wolf, the goat and the cabbage across, and nobody may be eaten.', learns: 'For that it has to find the best trip for each position. It gets no hints. It only learns that every trip costs 1.',
    start: 'The notebook begins empty. The weights of the network begin as small random numbers, so at first it has a favourite trip for no reason at all.', change: ADAM,
    ask: play([['All are on the near bank', [0, 0, 0, 0]], ['Only the goat is across', [0, 0, 1, 0]], ['All but the goat are across', [1, 1, 0, 1]]]),
  },
  hanoi: {
    ...puzzle('hanoi'), task: 'It will learn to move a tower to peg C, with as few moves as possible.', learns: 'For that it has to find a rule that works for every height. It gets no hints. It only learns that every move costs 1.',
    start: 'The notebook begins empty. The weights of the network begin as small random numbers, so at first it has a favourite move for no reason at all.', change: ADAM,
    ask: play([['2 discs on peg A', [0, 0]], ['3 discs on peg A', [0, 0, 0]], ['3 discs: the big one is on C, the others on B', [2, 1, 1]]]),
  },
  chess: {
    task: 'It will learn to find out which pieces are worth the most.', learns: 'For that it has to find five numbers, one for each kind of piece, only from who won its games.',
    start: 'All five numbers begin at 0. A queen is worth no more than a pawn to it, so it moves at random. That is fine here, because each kind of piece gets a correction of its own.', change: 'After a game it compares the result with the chance that it had given. This is gradient descent with a small learning rate. For each extra queen of the winner, in the first correction, the sum goes like this.',
    numbers: (sim) => ({ weights: sim.pieces(), name: 'Pawn, knight, bishop, rook, queen' }), first: (sim, rate) => ({ way: 'surprise', rate, before: 0, slope: 1 - 0.5, after: rate * 0.5 }),
    ask: (sim) => { const v = sim.pieces(); return [['a queen or a pawn', 4, 0], ['a rook or a knight', 3, 1], ['a bishop or a pawn', 2, 0]].map(([name, a, b]) => { const say = (k) => `the ${['pawn', 'knight', 'bishop', 'rook', 'queen'][k]}`; return row(`Which is worth more, ${name}?`, Math.abs(v[a] - v[b]) < 1e-6 ? 'both the same' : say(v[a] > v[b] ? a : b), say(a), v[a] - v[b] > 1e-6); }); },
  },
  gan: {
    task: 'The forger will learn to make dots that look real.', learns: 'For that it has to turn random numbers into the right places, and it only hears from the detective how real a dot looks.',
    start: `In both networks the weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: `${ADAM} Here is a weight of the detective.`, ...ofNet((sim) => sim.detective, 0.5),
    ask: (sim) => { const fakes = sim.fakes(); return crowd(near(fakes, sim.real), near(sim.real, fakes)); },
  },
  diffusion: {
    task: 'It will learn to make new dots that form the same shape as the real ones.', learns: 'For that it has to learn to see how much noise is in a dot, so that the noise can be taken away.',
    start: `The weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: ADAM, ...ofNet(),
    ask: (sim) => { const made = sim.made(); return crowd(near(made, sim.real), near(sim.real, made)); },
  },
  tokens: {
    task: 'It will learn to cut text into few pieces that come up often.', learns: 'For that it has to find which neighbours stand together most often, and make one piece of them.',
    start: 'There are no weights. It begins with an empty list, and every letter is a piece of its own.', change: 'There is no gradient either, only counting. If "i" and "n" stand side by side more often than any other pair, they are joined to "in". Then it counts again.', button: 'Ask it before it starts',
    ask: (sim) => (sim.settings.text === 'english' ? ['the', 'farmer', 'learning'] : ['el', 'granjero', 'estaba']).map((word) => { const [pieces] = sim.cut(word); return row(`Cut the word "${word}"`, `${pieces.map((p) => p.replace('_', '')).join(' · ')}`, 'one or two pieces', pieces.length <= 2); }),
  },
  nextword: {
    task: 'It will learn to say which word comes next.', learns: 'For that its 5,165 weights and biases have to hold what stands in 34 sentences, such as the capitals of eight countries.',
    start: `The weights begin as small random numbers, and the biases at 0. ${UNITS}`, change: ADAM, ...ofNet(),
    ask: (sim) => [['the capital of france is', 'paris'], ['the capital of japan is', 'tokyo'], ['the capital of atlantis is', null]].map(([start, truth]) => { const { word, share } = sim.best(start.split(' ')); return row(`"${start} ..."`, `${word === '.' ? 'the end' : word}, ${percent(share)} sure`, truth || 'nobody can know', truth ? word === truth : null); }),
  },
  rag: {
    task: 'It has to answer questions about a village that it has never heard of.', learns: 'Its weights learn nothing new for that. It has to find the right note in its library, and read the answer there.',
    start: 'There are no weights to set here. They were trained before, on other texts. The model begins with what it has in its memory, and the village of Millbury is not in there.', change: 'No weight is moved. If an answer is wrong, you change what it looks up: how notes are found, how many, and what it says when none fits.', button: 'Ask it without the notes',
    ask: (sim) => [0, 2, 9].map((k) => { const e = QUESTIONS[k]; if (!sim.steps) return row(e.ask, ['"At ten in the morning."', '', '"Mr. Robert Hill."', '', '', '', '', '', '', '"Yes, next to the town hall."'][k], e.note === null ? 'the notes do not say' : e.says, false); const got = sim.ask(e.ask), hit = e.note !== null && got.found.some((n) => n.i === e.note && n.alike > 0); return row(e.ask, hit ? e.says : got.answer === null ? '"I do not know."' : 'a note that does not fit', e.note === null ? 'the notes do not say' : e.says, e.note === null ? got.answer === null : hit); }),
  },
  agent: {
    task: 'It has to work out what a shopping list costs, with a price list and a calculator.', learns: 'It learns nothing for good. It has to find out step by step what is missing, and which tool gives it.',
    start: 'There are no weights to set here, and its memory begins empty. In a real agent, the thinking is done by a language model that was trained before.', change: 'No weight is moved. What changes from turn to turn is what it has in mind: each result of a tool is noted, and the next step is chosen with it.', button: 'Ask it before it starts',
    ask: (sim) => [0, 1, 4].map((k) => { const over = sim.done[k], truth = TASKS[k].sum(require('./agent').PRICES); return row(TASKS[k].goal, !over ? 'no answer yet' : over.stopped ? 'stopped without an answer' : `${over.answer} coins`, `${truth} coins`, !!over && over.right); }),
  },
};

// The model of a lesson as it is before the first correction.
const seedOf = (lesson) => SEED[lesson] || 1;
const fresh = (lesson, settings, seed = seedOf(lesson)) => (BEGIN[lesson].make ? BEGIN[lesson].make(settings, seed) : BY_KEY[lesson].create({ ...BY_KEY[lesson].defaults, ...settings }, seed));
const rateOf = (lesson) => (BY_KEY[lesson] ? BY_KEY[lesson].defaults.rate : lesson === 'digits' ? 0.1 : 0.01);

// The sum for one weight as it is written. Each line is worked out with the numbers as they stand in it, so that it can be checked.
const places = (rate, way) => (way === 'surprise' ? 4 : Math.max(2, Math.ceil(-Math.log10(rate))));
const rounded = (v, n) => { const t = Number(v.toFixed(n)); return t === 0 ? 0 : t; };
function sumOf({ way, rate, before, slope, size }) {
  const n = places(rate, way), was = rounded(before, n), write = (v, k = n) => rounded(v, k).toFixed(k), fine = (v) => { let k = 2; while (k < 5 && Math.abs(v) < 10 ** ((way === 'surprise' ? 2 : 1) - k)) k++; return [rounded(v, k), k]; };
  const [g, k] = fine(slope), push = size === undefined ? g : rounded(g / Number(fine(size)[0]), 2), m = size === undefined ? k : 2, up = way === 'surprise', step = rounded(rate * push, n), after = up ? was + step : was - step;
  const sign = push < 0 ? `(${write(push, m)})` : write(push, m);
  return [
    [way === 'surprise' ? 'The surprise' : 'The gradient', write(g, k)],
    ...(size === undefined ? [] : [['Divided by its usual size', `${write(g, k)} ÷ ${write(...fine(size))} = ${write(push, 2)}`]]),
    ['Old number', write(was)], ['New number', `${write(was)} ${up ? '+' : '-'} ${rate} × ${sign} = ${write(after)}`],
  ];
}

// All that is shown before the training: { task, learns, start, change, button, numbers, sum, asked }.
function beginning(lesson) {
  const b = BEGIN[lesson], rate = rateOf(lesson);
  return { ...b, button: b.button || 'Ask the untrained model', numbers: b.numbers ? b.numbers(fresh(lesson)) : null, sum: b.first ? sumOf(b.first(fresh(lesson), rate)) : null, asked: b.ask(fresh(lesson)) };
}
// The same questions before the training and now, side by side: [{ ask, truth, before, now, was, right, ... }].
const sideBySide = (lesson, settings, seed, sim) => { const before = BEGIN[lesson].ask(fresh(lesson, settings, seed)); return BEGIN[lesson].ask(sim).map((now, i) => ({ ...now, before: before[i].says, was: before[i].right, now: now.says })); };
const counted = (rows) => { const known = rows.filter((r) => r.right !== null); return { right: known.filter((r) => r.right).length, of: known.length }; };

module.exports = { BEGIN, beginning, counted, fresh, rateOf, sideBySide, sumOf };
