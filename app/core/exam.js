// The test of a trained model. It is made of examples that the model has not learned from, and is the same for every model of a lesson,
// whatever its settings and its luck, so that the results can be compared. Two numbers come out of it:
//   accuracy  from 0 to 1, higher is better: the share that it gets right. Where nothing is simply right or wrong, `right` says what counts
//   error     lower is better: how far off it is
// `by` says which of the two decides which model is better, and the other one decides between equals. `unsure` is how much of a
// difference can be chance. `test` tells the learner what the test is, and `fresh` that another one of the same kind can be drawn.
const { BY_KEY } = require('../lessons');
const { GAMES } = require('../games');
const { MODELS: PLAYERS } = require('./models');
const { houses } = require('./line');
const { PATTERNS } = require('./boundary');
const { sentences } = require('./mood');
const { SHAPES } = require('./gan');
const { Chess, WHITE } = require('./chess');
const { think } = require('./chess-learner');
const { TESTS } = require('./tokens');
const { ALL } = require('./digit-pictures');
const { highest, seededRandom } = require('./nn');

const FIRST = 4711; // the luck of the test that every model gets
const percent = (v) => `${(Math.floor(v * 1000) / 10).toFixed(1).replace('.0', '')}%`, two = (v) => (v < 100 ? v.toFixed(2) : 'huge'), money = (v) => (v > 1e3 ? 'far too much' : `${Math.round(v * 100)} thousand`), count = (v) => v.toFixed(1);
const share = (list, right) => (list.length ? list.filter(right).length / list.length : 0), mean = (list) => list.reduce((a, b) => a + b, 0) / (list.length || 1);
const loss = (p) => -Math.log(Math.max(1e-9, p));
// The model with other random numbers, so that testing it does not touch those that it trains with.
const beside = (sim, random) => Object.assign(Object.create(Object.getPrototypeOf(sim)), sim, { random });
const clip = (v) => Math.max(-1, Math.min(1, v));
const dotsOf = (pattern, n, random) => Array.from({ length: n }, (_, i) => { const label = i % 2, [a, b] = PATTERNS[pattern].make(label, random); return { x: [clip(a), clip(b)], label }; });
// How many of the one crowd have one of the other close by, and how far the crowds are apart.
const near = (list, others) => share(list, (a) => others.some((b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.12));
function crowds(made, real) {
  const far = (A, B) => { let s = 0; for (const a of A) for (const b of B) s += Math.hypot(a[0] - b[0], a[1] - b[1]); return s / (A.length * B.length); };
  return { accuracy: (near(made, real) + near(real, made)) / 2, error: Math.sqrt(Math.max(0, 2 * far(real, made) - far(real, real) - far(made, made))) };
}
const twoGroups = (list, predict) => ({ accuracy: share(list, (e) => (predict(e.x) > 0.5) === (e.label === 1)), error: mean(list.map((e) => { const p = Math.max(0.01, Math.min(0.99, predict(e.x))); return loss(e.label ? p : 1 - p); })) });
const LOSS = { name: 'Loss', format: two, about: 'How little belief it gave to the right answers. 0 would be perfect.' };
const puzzle = {
  right: 'Positions where it picks a best move', error: { name: 'Training', format: (v) => (v >= 300 ? 'gave up' : `${v} attempts`), about: 'How many attempts it needed until it had learned the puzzle. Fewer is better.' }, unsure: () => 0.005,
  run: ({ game, learner, settings, attempts = 0 }, seed) => {
    const { puzzle: rules, fewest, bigger, sizes } = GAMES[game], random = seededRandom(seed), size = bigger && PLAYERS[settings ? settings.model : 'reader'].largest >= bigger ? bigger : sizes[sizes.length - 1];
    const positions = []; while (positions.length < 300) { const p = rules.scramble(size, random); if (!rules.isSolved(p)) positions.push(p); }
    const accuracy = share(positions, (p) => { const next = rules.play(p, learner.network.ranked(p)[0]); return !!next && fewest(next) === fewest(p) - 1; });
    return { accuracy, error: attempts, n: positions.length };
  },
};

const EXAM = {
  line: {
    test: '1,000 houses that no model has learned from', fresh: true, by: 'error', right: 'Guesses within 10% of the real price', error: { name: 'Average miss', format: money, about: 'How far a guess is from the real price, on average.' }, unsure: () => 0.005,
    run: (sim, seed) => { const list = houses(1000, sim.settings.luck, seededRandom(seed)), off = list.map((e) => Math.abs(sim.predict(e.x) - e.y)); return { accuracy: share(off.map((v, i) => v / Math.abs(list[i].y)), (v) => v <= 0.1), error: mean(off), n: 1000 }; },
    own: (sim) => share(sim.train, (e) => Math.abs(sim.predict(e.x) - e.y) <= 0.1 * Math.abs(e.y)),
  },
  boundary: {
    test: '1,000 new dots of the same pattern', fresh: true, right: 'Dots on the right side', error: LOSS,
    run: (sim, seed) => ({ ...twoGroups(dotsOf(sim.settings.pattern, 1000, seededRandom(seed)), (x) => sim.predict(x)), n: 1000 }), own: (sim) => sim.right(sim.train),
  },
  flowers: {
    test: '50 real flowers that were kept back. With new luck it is another 50, so small differences mean little', right: 'Flowers named rightly', error: LOSS,
    run: (sim) => ({ accuracy: sim.right(sim.unseen), error: mean(sim.unseen.map((e) => loss(Math.max(0.01, sim.predict(e.x)[e.label])))), n: sim.unseen.length }), own: (sim) => sim.right(sim.train),
  },
  tree: {
    test: '1,000 new dots, all with their right colour', fresh: true, right: 'Dots with the right colour', error: LOSS,
    run: (sim, seed) => ({ ...twoGroups(dotsOf(sim.settings.pattern, 1000, seededRandom(seed)), (x) => sim.predict(x)), n: 1000 }), own: (sim) => sim.right(sim.train),
  },
  clusters: {
    test: 'the groups that the data was really made from. With real data nobody could tell you that', right: 'Dots in the right group', error: { name: 'Average distance', format: two, about: 'How far a dot is from its centre. More centres always make it smaller, so it does not decide.' }, unsure: () => 0,
    run: (sim) => {
      const pairs = []; sim.centres.forEach((_, k) => { for (let g = 0; g < sim.settings.groups; g++) pairs.push([k, g, sim.points.filter((p, i) => sim.belongs[i] === k && p.hidden === g).length]); });
      const found = new Set(), real = new Set(); let right = 0; // each real group counts for one found group only: the one that holds most of it
      for (const [k, g, n] of pairs.sort((a, b) => b[2] - a[2])) if (!found.has(k) && !real.has(g)) { found.add(k); real.add(g); right += n; }
      return { accuracy: right / sim.points.length, error: sim.scores().distance, n: sim.points.length };
    },
  },
  digits: {
    test: '300 pictures that no model has learned from', right: 'Digits read rightly', error: LOSS,
    run: ({ model }) => { const list = ALL.slice(1200, 1500), all = list.map((e) => model.forward(e.x).p); return { accuracy: share(list, (e) => highest(all[list.indexOf(e)]) === e.label), error: mean(all.map((p, i) => loss(Math.max(0.01, p[list[i].label])))), n: 300 }; },
    own: ({ model, settings }) => share(ALL.slice(0, Math.min(200, settings ? settings.examples : 200)), (e) => highest(model.forward(e.x).p) === e.label),
  },
  squeeze: {
    test: 'pictures that no model has learned from', right: 'Points of the picture that come back nearly the same', error: { name: 'Difference', format: percent, about: 'How far each point of a rebuilt picture is from the original, on average.' }, by: 'error', unsure: () => 0.002,
    run: (sim) => { const off = sim.unseen.map((e) => { const { picture } = sim.rebuild(e.x); return Array.from(e.x, (v, i) => Math.abs(v - picture[i])); }).flat(); return { accuracy: share(off, (v) => v <= 0.15), error: mean(off), n: sim.unseen.length }; },
    own: (sim) => share(sim.train.slice(0, 100).flatMap((e) => { const { picture } = sim.rebuild(e.x); return Array.from(e.x, (v, i) => Math.abs(v - picture[i])); }), (v) => v <= 0.15),
  },
  letters: {
    test: 'words that were kept back. With new luck these are other words, so small differences mean little', right: 'Next letters guessed rightly', error: { name: 'Hesitation', format: count, about: 'Between how many letters it is torn on average, also called perplexity. 1 would be perfect.' }, by: 'error', unsure: () => 0.1,
    run: (sim) => ({ accuracy: letters(sim, sim.unseen), error: sim.choices(sim.unseen), n: sim.unseen.reduce((s, w) => s + w.length + 1, 0) }), own: (sim) => letters(sim, sim.train),
  },
  meanings: {
    test: 'whether the closest words are of the same kind. The kinds were never told to it', right: 'Closest words of the same kind', error: { name: 'Overlap', format: two, about: 'How much the kinds run into each other. 0 means that they stand far apart.' }, unsure: () => 0,
    run: (sim) => { const s = sim.scores(); return { accuracy: s.friends, error: 1 - Math.min(1, s.gap), n: 48 }; },
  },
  mood: {
    test: 'all sentences that it has not learned from, one in five with "not"', right: 'Sentences judged rightly', error: LOSS, unsure: () => 0.005,
    run: (sim) => {
      const seen = new Set(sim.train.map((s) => s.text)), { rest, tricky } = sentences('all', seededRandom(FIRST)), all = [...rest, ...tricky].filter((s) => !seen.has(s.text)), plain = all.filter((s) => !s.tricky), hard = all.filter((s) => s.tricky);
      const right = (s) => (sim.read(s.text).p > 0.5) === (s.label === 1), off = (s) => { const { p } = sim.read(s.text); return loss(Math.max(0.01, s.label ? p : 1 - p)); };
      return { accuracy: 0.8 * share(plain, right) + 0.2 * share(hard, right), error: 0.8 * mean(plain.map(off)) + 0.2 * mean(hard.map(off)), n: all.length };
    }, own: (sim) => sim.right(sim.train),
  },
  attention: {
    test: '1,000 new rows', fresh: true, right: 'Right answers', error: { name: 'Looks elsewhere', format: percent, about: 'How much of its attention goes to the wrong places.' },
    run: (sim, seed) => { const probe = beside(sim, seededRandom(seed)); let right = 0, sure = 0, n = 0; for (let k = 0; k < 1000; k++) { const e = probe.make(); e.asks.forEach((ask, t) => { const { p } = sim.look(e, ask); if (highest(p) === e.wants[t]) right++; sure += p[e.wants[t]]; n++; }); } return { accuracy: right / n, error: 1 - sure / n, n }; },
  },
  maze: {
    test: 'its best route, followed without trying anything out', right: 'How close its route is to the shortest one', error: { name: 'Extra moves', format: (v) => (v >= 99 ? 'never arrives' : String(v)), about: 'How many moves its route is longer than the shortest safe one.' }, unsure: () => 0,
    run: (sim) => { const { moves } = sim.follow(); return { accuracy: moves === null ? 0 : Math.min(1, sim.shortest / moves), error: moves === null ? 99 : Math.max(0, moves - sim.shortest), n: 1 }; },
  },
  river: { ...puzzle, test: '300 mixed-up positions. This puzzle has only nine, so it has met all of them' },
  hanoi: { ...puzzle, test: '300 mixed-up towers, with 10 discs where the model can take them in. It never practises more than 8', fresh: true },
  chess: {
    test: '20 games against a player that moves at random, always the same 20 openings', fresh: true, right: 'Points won', error: { name: 'Lost or drawn', format: percent, about: 'The share of points that it gave away. A draw gives away half a point.' }, unsure: () => 0.05,
    run: (sim, seed) => {
      const points = Array.from({ length: 20 }, (_, g) => {
        const random = seededRandom(seed + g), game = new Chess(), side = g % 2 ? 8 : WHITE; let end = null;
        for (let k = 0; k < 160 && !end; k++) { if (game.turn === side && k > 1) game.play(think(game, sim.w, random).move); else { const all = game.moves(); game.play(all[Math.floor(random() * all.length)]); } end = game.ending(); }
        return !end || end.winner === null ? 0.5 : end.winner === side ? 1 : 0;
      });
      return { accuracy: mean(points), error: 1 - mean(points), n: 20 };
    },
  },
  gan: {
    test: '200 new fakes beside 200 new real dots', fresh: true, right: 'Dots in the right places', error: { name: 'Apart', format: two, about: 'How far real and made dots are apart as crowds. By luck alone it is about 0.1.' }, unsure: () => 0.03,
    run: (sim, seed) => { const random = seededRandom(seed), probe = beside(sim, random), real = Array.from({ length: 200 }, () => SHAPES[sim.settings.shape].make(random)); return { ...crowds(real.map(() => [...sim.forger.forward(probe.noise())]), real), n: 200 }; },
  },
  diffusion: {
    test: '200 dots made from new noise, beside 200 new real ones', fresh: true, right: 'Dots in the right places', error: { name: 'Apart', format: two, about: 'How far real and made dots are apart as crowds. By luck alone it is about 0.1.' }, unsure: () => 0.03,
    run: (sim, seed) => { const random = seededRandom(seed), probe = beside(sim, random), real = Array.from({ length: 200 }, () => SHAPES[sim.settings.shape].make(random)); probe.known = null; probe.seeds = real.map(() => probe.noise()); return { ...crowds(probe.made(), real), n: 200 }; },
  },
  tokens: {
    test: 'two sentences that it has not learned from', right: 'Words that fit into one or two pieces', error: { name: 'Pieces for a word', format: two, about: 'How many pieces a word needs on average. Fewer is less to read.' }, unsure: () => 0, by: 'error',
    run: (sim) => { const cut = sim.cut(TESTS[sim.settings.text]); return { accuracy: share(cut, (p) => p.length <= 2), error: mean(cut.map((p) => p.length)), n: cut.length }; },
  },
  nextword: {
    test: 'the capitals of eight countries. It read them in its training, so this tests its memory', right: 'Capitals it knows', error: { name: 'Hesitation', format: count, about: 'Between how many words it is torn on average, also called perplexity.' }, unsure: () => 0,
    run: (sim) => { const s = sim.scores(); return { accuracy: s.facts, error: s.choices, n: 8 }; },
  },
  rag: {
    test: '12 questions about the village, two of which the notes cannot answer', right: 'Right answers', error: { name: 'Invented', format: percent, about: 'Answers that sound fine and are wrong.' }, unsure: () => 0,
    run: (sim) => { const s = sim.scores(); return { accuracy: s.right, error: s.invented, n: 12 }; },
  },
  agent: {
    test: 'its 8 goals', right: 'Goals reached', error: { name: 'Wrong answers', format: percent, about: 'Goals that ended with a wrong answer, given with confidence.' }, unsure: () => 0,
    run: (sim) => { const s = sim.scores(); return { accuracy: s.right, error: s.wrong, n: 8 }; },
  },
};
function letters(sim, words) { let right = 0, n = 0; for (const word of words) { const want = `${word}.`; sim.read(`.${word}`).forEach(({ p }, t) => { if (LETTERS[highest(p)] === want[t]) right++; n++; }); } return n ? right / n : 0; }
const { LETTERS } = require('./letters');

// One model put to the test: { accuracy, error, n, own }. `own` is how well it does on the examples that it has learned from, where there are any.
function examine(lesson, sim, seed = FIRST) { const e = EXAM[lesson], { accuracy, error, n } = e.run(sim, seed); return { accuracy, error: Number.isFinite(error) ? error : 1e9, n, own: e.own ? e.own(sim) : null }; }

// 1 when `a` is better than `b`, -1 when it is worse, and 0 when it is about the same. What can be chance counts as the same.
function compare(lesson, a, b) {
  const e = EXAM[lesson], first = e.by || 'accuracy', most = Math.max(a.accuracy, b.accuracy), low = Math.min(a.error, b.error);
  // a share of n examples is unsure by about one standard error, and an error that only breaks a tie has to differ by a seventh
  const chance = { accuracy: Math.sqrt((most * (1 - most) + 1e-6) / Math.min(a.n, b.n)), error: 0.15 * low }; if (e.unsure) chance[first] = e.unsure();
  const judge = (key) => { const format = key === 'error' ? e.error.format : percent, d = a[key] - b[key]; return format(a[key]) === format(b[key]) || Math.abs(d) <= chance[key] ? 0 : Math.sign(d) * (key === 'error' ? -1 : 1); };
  const even = (first === 'error' ? e.error.format : percent)(a[first]) === (first === 'error' ? e.error.format : percent)(b[first]);
  return even && lesson !== 'clusters' ? judge(first === 'accuracy' ? 'error' : 'accuracy') : judge(first);
}

module.exports = { EXAM, FIRST, compare, examine, percent };
