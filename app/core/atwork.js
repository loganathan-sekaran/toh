// What each model looks like while it learns: the same example from the first correction to the last, with the real numbers of the
// model on it. AtWork.js draws it. Each entry of SEE takes the model as it is and gives
//   layers  [{ name, nodes: [{ v, text, fill, right, pixels }] }]   `v` from -1 to 1 is how strongly a node answers
//   wires   for each gap between two layers [{ i, j, w, blame }]     from node i to node j, with its weight and its share of the blame
//   out     how many layers belong to the answer (the last one, if nothing is said)
//   truth, error   [name, text], or null       say  a sentence for each part, of at most 150 characters
//   at      for each part: how many layers are reached, and whether truth and error, the way back or the change are shown
// It is null for a setting that has nothing to look into, such as a model that only remembers. Only part of a large layer is
// shown, always the same nodes, so that they can be followed.
const { highest } = require('./nn');
const { LETTERS } = require('./letters');
const { NAMES } = require('./attention');
const { NAMES: WAYS } = require('./maze');

const two = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2), percent = (v) => `${Math.round(v * 100)}%`, most = (v) => Math.max(-1, Math.min(1, v));
const first = (n, all) => Array.from({ length: Math.min(n, all) }, (_, i) => i);
const units = (n, all, name = 'units') => (n < all ? `${n} of ${all}` : name);
const BACK = 'The error goes back the way the numbers came. The thicker a red line, the more its weight was to blame.';
// What the correction did to the example that is followed. `close` is how near it is to the right answer: it can also move away.
const CHANGE = (many, name, was, is) => `${many.startsWith('1 ') ? 'This time a single example counts:' : `All ${many} are averaged, then`} each weight moves. ${name} ${was.now === is.now ? `is still ${is.now}: one step is small.` : `goes from ${was.now} to ${is.now}${is.close < was.close ? '. This time the others pulled it away' : ''}.`}`;
// The parts of a correction of a network with `n` layers: goes in, forward, output, error, back, change.
const STAGES = (n, out = 1) => [{ to: 1 }, { to: Math.max(1, n - out), run: true }, { to: n }, { to: n, error: true }, { to: n, error: true, back: true }, { to: n, error: true, change: true }];

// The layers of a `Net` between the first and the last one, and the wires of all of them. `shown` lists for each layer the nodes
// that are drawn, `g` the blame of every weight for this example.
const wiresOf = (net, g, shown) => net.layers.map((l, k) => shown[k].flatMap((a, i) => shown[k + 1].map((b, j) => ({ i, j, w: l.w[a * l.n + b], blame: g[k].w[a * l.n + b] }))));
const dots = (out, shown, top = 1) => shown.map((a) => ({ v: most(out[a] / top) }));
// The example that is followed: one that the model gets wrong at the start, so that there is something to learn.
function follow(sim, list, wrong) { if (sim.followed === undefined) sim.followed = Math.max(0, list.findIndex(wrong)); return list[sim.followed]; }

const SEE = {
  boundary(sim) {
    const e = follow(sim, sim.train, (x) => (sim.predict(x.x) > 0.5) !== (x.label === 1)), { net } = sim, outs = net.trace(e.x), p = outs[outs.length - 1][0], n = net.sizes.length;
    const shown = net.sizes.map((size, k) => first(k === 0 ? 2 : 5, size)), colour = e.label ? 'orange' : 'blue';
    return {
      layers: [{ name: 'dot', nodes: [{ text: `→ ${two(e.x[0])}` }, { text: `↑ ${two(e.x[1])}` }] }, ...net.sizes.slice(1, -1).map((size, k) => ({ name: units(5, size), nodes: dots(outs[k + 1], shown[k + 1]) })), { name: 'output', nodes: [{ text: two(p), fill: p }] }],
      wires: wiresOf(net, net.slopes([e]), shown), truth: ['right', String(e.label)], error: ['error', two(p - e.label)], at: STAGES(n),
      say: [`We follow one ${colour} dot. It lies at ${two(e.x[0])} to the right and ${two(e.x[1])} up. These two numbers go in.`,
        n > 2 ? 'Each unit takes both numbers times its weights and adds them up. A bright unit answers strongly.' : 'Both numbers are taken times their weights and added up. There are no units in between.',
        `The output is ${two(p)}. So it is ${percent(p)} sure that this dot is orange.`,
        `The dot is ${colour}, so ${e.label} would be right. The error is ${two(p)} - ${e.label} = ${two(p - e.label)}.`, BACK, ''],
      done(was) { return CHANGE(`${sim.settings.batch || 24} dots`, 'This output', was, this); }, now: two(p), close: -Math.abs(p - e.label),
    };
  },
  flowers(sim) {
    if (sim.settings.model === 'nearest') return null;
    const e = follow(sim, sim.train, (x) => highest(sim.predict(x.x)) !== x.label), { net } = sim, outs = net.trace(e.x), p = outs[outs.length - 1], n = net.sizes.length, names = ['Setosa', 'Versicolor', 'Virginica'], kind = names[e.label];
    const shown = net.sizes.map((size, k) => first(k && k < n - 1 ? 5 : 9, size));
    return {
      layers: [{ name: 'in cm', nodes: sim.use.map((k) => ({ text: String(e.cm[k]) })) }, ...net.sizes.slice(1, -1).map((size, k) => ({ name: units(5, size), nodes: dots(outs[k + 1], shown[k + 1]) })), { name: 'chances', nodes: names.map((name, k) => ({ text: name, fill: p[k], right: k === e.label })) }],
      wires: wiresOf(net, net.slopes([e]), shown), truth: ['right', kind], error: ['missing', two(1 - p[e.label])], at: STAGES(n),
      say: [`We follow one flower. Its petal is ${e.cm[2]} cm long and ${e.cm[3]} cm wide. ${sim.use.length > 2 ? 'Four measurements go' : sim.use[0] === 0 ? 'The outer leaves go' : 'Both numbers go'} in.`,
        n > 2 ? 'Each unit takes the numbers times its weights and adds them up.' : 'Each kind has its own weights. It takes the numbers times these weights and adds them up.',
        `The three scores become chances: ${names.map((name, k) => `${name} ${percent(p[k])}`).join(', ')}.`,
        `It is a ${kind}. That got ${two(p[e.label])} and should have got 1, so ${two(1 - p[e.label])} is missing.`, BACK, ''],
      done(was) { return CHANGE(`${sim.settings.batch || 16} flowers`, `The chance of ${kind}`, was, this); }, now: percent(p[e.label]), close: p[e.label],
    };
  },
  squeeze(sim) {
    const e = follow(sim, sim.train, (x) => x.label === 0), { net } = sim, outs = net.trace(e.x), miss = sim.miss(e.x, outs[4]), g = net.slopes([{ x: e.x, y: e.x }]), some = first(5, 32), code = first(6, sim.code), l = net.layers;
    // the picture is one node: its line to a unit stands for all 64 weights, by their average size
    const size = (w, of, n, stride, from) => { let s = 0; for (let k = 0; k < n; k++) s += Math.abs(w[of(k, from, stride)]); return s / n; };
    const ends = (k, w) => some.map((u, j) => (k === 0 ? { i: 0, j, w: size(l[0].w, (a) => a * 32 + u, 64), blame: size(g[0].w, (a) => a * 32 + u, 64) } : { i: j, j: 0, w: size(l[3].w, (a) => u * 64 + a, 64), blame: size(g[3].w, (a) => u * 64 + a, 64) }));
    const between = (k, from, to) => from.flatMap((a, i) => to.map((b, j) => ({ i, j, w: l[k].w[a * l[k].n + b], blame: g[k].w[a * l[k].n + b] })));
    return {
      layers: [{ name: 'input', nodes: [{ pixels: e.x }] }, { name: '5 of 32', nodes: dots(outs[1], some) }, { name: 'code', nodes: code.map((k) => ({ text: outs[2][k].toFixed(1), fill: Math.abs(outs[2][k]) })) }, { name: '', nodes: dots(outs[3], some) }, { name: 'copy', nodes: [{ pixels: outs[4] }] }],
      wires: [ends(0), between(1, some, code), between(2, code, some), ends(3)], truth: null, error: ['off by', percent(miss)], at: STAGES(5),
      say: [`We follow one picture, a ${e.label}. Its 64 dots go in as 64 numbers.`, `The first half squeezes them into ${sim.code === 1 ? 'one number' : `${sim.code} numbers`}, the code. The second half has only this code to work with.`,
        'Out come 64 numbers again, the copy. At first it is only a grey cloud.', `The right answer is the picture itself. Each dot of the copy is off by ${percent(miss)} on average.`, BACK, ''],
      done(was) { return CHANGE(`${sim.settings.batch || 16} pictures`, 'The difference', was, this); }, now: `${(miss * 100).toFixed(1)}%`, close: -miss,
    };
  },
  diffusion(sim) {
    if (!sim.followed) { const real = sim.real[3], noise = [0.7, -0.9], a = Math.cos(0.98 * Math.PI / 4), n = Math.sqrt(1 - a * a); sim.followed = { x: [...real.map((v, i) => a * 1.6 * v + n * noise[i]), 1, 0, 0, -1], y: noise }; }
    const e = sim.followed, { net } = sim, outs = net.trace(e.x), p = outs[3], shown = [[0, 1, 2], first(5, 32), first(5, 32), [0, 1]], miss = Math.hypot(p[0] - e.y[0], p[1] - e.y[1]);
    return {
      layers: [{ name: 'noisy dot', nodes: [{ text: `→ ${two(e.x[0])}` }, { text: `↑ ${two(e.x[1])}` }, { text: 'turn' }] }, { name: '5 of 32', nodes: dots(outs[1], shown[1]) }, { name: '', nodes: dots(outs[2], shown[2]) }, { name: 'guess', nodes: [{ text: two(p[0]) }, { text: two(p[1]) }] }],
      wires: wiresOf(net, net.slopes([e]), shown), truth: ['real noise', `${e.y[0]}, ${e.y[1]}`], error: ['off by', two(miss)], at: STAGES(4),
      say: ['We follow one real dot that was pushed away by noise. Its place goes in, and how much noise was used.', 'Two layers of units take these numbers times their weights and add them up.', `It guesses the noise: ${two(p[0])} to the right and ${two(p[1])} up.`,
        `We mixed the noise in ourselves: ${e.y[0]} and ${e.y[1]}. So we know that the guess is off by ${two(miss)}.`, BACK, ''],
      done(was) { return CHANGE(`${sim.settings.batch || 64} dots`, 'The miss', was, this); }, now: two(miss), close: -miss,
    };
  },
  gan(sim) {
    const z = sim.seeds[0], made = sim.forger.trace(z), fake = made[3], seen = sim.detective.trace(fake), p = seen[3][0], some = first(4, 24), gd = sim.detective.zeros(), gf = sim.forger.zeros();
    sim.forger.back(made, sim.detective.back(seen, Float64Array.of(p - 1), gd), gf);
    return {
      layers: [{ name: 'noise', nodes: z.map((v) => ({ v })) }, { name: '', nodes: dots(made[1], some) }, { name: 'forger', nodes: dots(made[2], some) }, { name: 'fake', nodes: [{ text: fake[0].toFixed(1) }, { text: fake[1].toFixed(1) }] }, { name: '', nodes: dots(seen[1], some) }, { name: 'detective', nodes: dots(seen[2], some) }, { name: '', nodes: [{ text: two(p), fill: p }] }],
      wires: [...wiresOf(sim.forger, gf, [[0, 1], some, some, [0, 1]]), ...wiresOf(sim.detective, gd, [[0, 1], some, some, [0]])], still: [3, 4, 5], truth: ['wanted', '1'], error: ['error', two(p - 1)],
      at: [{ to: 1 }, { to: 4, run: true }, { to: 7 }, { to: 7, error: true }, { to: 7, error: true, back: true }, { to: 7, error: true, change: true }],
      say: ['We follow one fake. The forger begins with two random numbers, the noise.', `The forger turns them into a dot, at ${two(fake[0])} to the right and ${two(fake[1])} up.`, `The detective looks at this dot and says ${two(p)}. 1 would mean real, 0 fake.`,
        `The forger wants to hear 1. So its error is ${two(p)} - 1 = ${two(p - 1)}.`, 'The error goes back through the detective, which stays as it is, and into the forger.', ''],
      done: (was) => `Before this, the detective learned from 64 dots. Then the forger moved. For this fake it now says ${two(p)}, and not ${was.now}.`, now: two(p),
    };
  },
  nextword(sim) {
    const START = 'the capital of france is', e = sim.examples.find((x) => x.start.join(' ') === START), { net, V } = sim, outs = net.trace(e.x), p = outs[2], n = Math.min(5, sim.settings.context), words = Array.from({ length: n }, (_, k) => e.start[e.start.length - 1 - k] || '(start)');
    const shown = [words.map((_, k) => k * V + (sim.id[words[k]] === undefined ? 0 : sim.id[words[k]])), first(5, net.sizes[1]), ['paris', 'rome', 'tokyo', 'hay'].map((w) => sim.id[w])], share = p[sim.id.paris];
    const swap = (list) => list.slice().reverse(), wires = wiresOf(net, net.slopes([e]), shown);
    return {
      layers: [{ name: `last ${n}`, nodes: swap(words).map((text) => ({ text })) }, { name: units(5, net.sizes[1]), nodes: dots(outs[1], shown[1]) }, { name: '4 of 53', nodes: shown[2].map((k) => ({ text: sim.vocab[k], fill: p[k], right: sim.vocab[k] === e.word })) }],
      wires: [wires[0].map((w) => ({ ...w, i: n - 1 - w.i })), wires[1]], truth: ['next word', e.word], error: ['missing', two(1 - share)], at: STAGES(3),
      say: [`We follow one place in the text: "${START} ...". It sees the last ${n === 1 ? 'word' : `${n} words`}.`, 'Every word has its own weights to the units. The units add up what comes in.', `Each of the 53 words gets a chance. "Paris" gets ${percent(share)}.`,
        `The next word is "paris". It should have got 1 and got ${two(share)}, so ${two(1 - share)} is missing.`, BACK, ''],
      done(was) { return CHANGE(`${sim.settings.batch || 16} places in the text`, 'The chance of "paris"', was, this); }, now: `${(share * 100).toFixed(1)}%`, close: share,
    };
  },
  mood(sim) {
    const e = follow(sim, sim.train, (x) => (sim.read(x.text).p > 0.5) !== (x.label === 1)), { parts, p } = sim.read(e.text), shown = parts.slice(0, 7), mood = e.label ? 'happy' : 'sad', word = shown[shown.length - 1];
    return {
      layers: [{ name: 'words', nodes: shown.map((x) => ({ text: x.key })) }, { name: 'happy?', nodes: [{ text: two(p), fill: p }] }],
      wires: [shown.map((x, i) => ({ i, j: 0, w: x.weight, blame: p - e.label, tell: x.weight.toFixed(1) }))], truth: ['right', String(e.label)], error: ['error', two(p - e.label)], at: STAGES(2),
      say: [`We follow one sentence: "${e.text}". Each word goes in on its own.`, `Each word has one weight, written on its line. The one of "${word.key}" is ${word.weight.toFixed(1)}. They are added up.`, `The sum is squeezed to between 0 and 1. It says ${two(p)}: ${percent(p)} sure that it is happy.`,
        `The sentence is ${mood}, so ${e.label} would be right. The error is ${two(p)} - ${e.label} = ${two(p - e.label)}.`, 'The error goes straight back to the words of the sentence. Each gets the same share of the blame.', ''],
      done(was) { return CHANGE(`${sim.settings.batch || 8} sentences`, 'This output', was, this); }, now: two(p), close: -Math.abs(p - e.label),
    };
  },
  letters(sim) {
    if (sim.settings.model !== 'rnn') return null;
    const word = sim.train[0], at = Math.min(2, word.length - 1), seen = sim.read(`.${word}`)[at], want = word[at], { H, w } = sim, some = first(5, H), i = seen.i, rivals = [want, ...'eaot'].filter((x, k, all) => all.indexOf(x) === k).slice(0, 4), ids = rivals.map((x) => LETTERS.indexOf(x)), share = seen.p[LETTERS.indexOf(want)];
    const e = seen.p.map((v, k) => v - (LETTERS[k] === want ? 1 : 0)), blame = some.map((a) => { let s = 0; for (let k = 0; k < 27; k++) s += e[k] * w.y[a * 27 + k]; return s * (1 - seen.h[a] ** 2); });
    const memory = some.map((a) => { let s = 0; for (let b = 0; b < H; b++) s += seen.before[b] * w.h[b * H + a]; return s; }), read = word.slice(0, at);
    return {
      layers: [{ name: 'goes in', nodes: [{ text: LETTERS[i] }, { text: 'memory' }] }, { name: `new memory`, nodes: dots(seen.h, some) }, { name: '4 of 27', nodes: ids.map((k, q) => ({ text: rivals[q], fill: seen.p[k], right: rivals[q] === want })) }],
      wires: [[...some.map((a, j) => ({ i: 0, j, w: w.x[i * H + a], blame: blame[j] })), ...some.map((a, j) => ({ i: 1, j, w: memory[j], blame: blame[j] * Math.abs(seen.before[a]) }))], some.flatMap((a, q) => ids.map((k, j) => ({ i: q, j, w: w.y[a * 27 + k], blame: e[k] * seen.h[a] })))],
      truth: ['next letter', want], error: ['missing', two(1 - share)], at: STAGES(3),
      say: [`We follow the word "${word}". It has read "${read}". The letter ${LETTERS[i]} goes in, together with the memory of what came before.`, `Both are taken times their weights. That makes the new memory, ${H} numbers. ${Math.min(5, H)} are shown.`, `From the memory comes a chance for each letter. The letter ${want} gets ${percent(share)}.`,
        `The word goes on with ${want}. It should have got 1 and got ${two(share)}, so ${two(1 - share)} is missing.`, 'The error goes back to the memory, and from there letter by letter to the start of the word.', ''],
      done(was) { return CHANGE(`${sim.settings.batch || 8} words`, `The chance of ${want}`, was, this); }, now: `${(share * 100).toFixed(1)}%`, close: share,
    };
  },
  attention(sim) {
    if (sim.settings.model !== 'learned') return null;
    const e = sim.tests[0], ask = e.asks[0], want = e.wants[0], { a, p } = sim.look(e, ask), look = sim.settings.task === 'lookup', name = look ? NAMES[ask] : `answer ${ask + 1}`, share = p[want], says = highest(p), shown = first(6, a.length);
    const score = (key) => { let s = 0; for (let d = 0; d < sim.D; d++) s += sim.q[ask * sim.D + d] * sim.k[key * sim.D + d]; return s; };
    return {
      layers: [{ name: 'question', nodes: [{ text: look ? `${name}?` : name }] }, { name: 'attention', nodes: shown.map((i) => ({ text: look ? `${NAMES[e.keys[i]]}: ${e.digits[i] + 1}` : `${i + 1}: ${e.digits[i] + 1}`, fill: a[i], right: look ? e.keys[i] === ask : undefined })) }, { name: 'it says', nodes: [{ text: String(says + 1) }] }],
      wires: [shown.map((i) => ({ i: 0, j: i, w: score(e.keys[i]), blame: a[i] - (e.digits[i] === want ? a[i] / Math.max(1e-6, share) : 0), tell: percent(a[i]) })), shown.map((i) => ({ i, j: 0, w: a[i], blame: 0 }))],
      truth: ['right', String(want + 1)], error: ['missing', two(1 - share)], at: STAGES(3),
      say: [look ? `We follow one question: what does ${name} have? The question goes in, and ${a.length} people with a number each.` : `We follow one task: ${name} of a row of ${a.length} numbers.`, 'The query of the question is compared with the key of each item. The better they fit, the larger the share.', `The answer is read in these shares. Most of it comes from the number ${says + 1}.`,
        `Right is ${want + 1}. It got ${two(share)} of the attention and should have got 1, so ${two(1 - share)} is missing.`, 'The error goes back to the query and the keys. Items that were looked at wrongly get the blame.', ''],
      done(was) { return CHANGE(`${sim.settings.batch || 8} examples`, 'The share of the right number', was, this).replace('each weight moves', 'queries and keys move'); }, now: percent(share), close: share,
    };
  },
  meanings(sim) {
    const i = sim.id.cat, p = sim.chances(i), { D } = sim, axes = first(5, D), words = ['sleeps', 'hay', 'road', 'dinner'], ids = words.map((w) => sim.id[w]), share = p[ids[0]], e = ids.map((k) => p[k] - (k === ids[0] ? 1 : 0));
    return {
      layers: [{ name: 'word', nodes: [{ text: 'cat' }] }, { name: 'its place', nodes: axes.map((d) => ({ text: two(sim.place[i * D + d]), fill: Math.min(1, Math.abs(sim.place[i * D + d]) / 3) })) }, { name: '4 of 50', nodes: words.map((text, k) => ({ text, fill: Math.min(1, p[ids[k]] * 3), right: k === 0 })) }],
      wires: [axes.map((d, j) => ({ i: 0, j, w: sim.place[i * D + d], blame: e.reduce((s, v, k) => s + v * sim.pull[ids[k] * D + d], 0) })), axes.flatMap((d, a) => ids.map((k, j) => ({ i: a, j, w: sim.pull[k * D + d], blame: e[j] * sim.place[i * D + d] })))],
      truth: ['near it', words[0]], error: ['missing', two(1 - share)], at: STAGES(3),
      say: ['We follow the word "cat" in the sentence "the cat sleeps on straw".', `Its weights are its place on the map: ${axes.slice(0, 2).map((d) => two(sim.place[i * D + d])).join(' and ')}.`, `From this place comes a chance for each word to stand nearby. "Sleeps" gets ${(share * 100).toFixed(1)}%.`,
        `"Sleeps" does stand nearby. It got only ${two(share)}, so ${two(1 - share)} is missing. The other words got that instead.`, 'The error goes back to the place of "cat". It is pulled towards the words that it met.', ''],
      done(was) { return CHANGE(`${sim.settings.batch || 12} words`, 'The chance of "sleeps"', was, this).replace('each weight moves', 'each word moves on the map'); }, now: `${(share * 100).toFixed(1)}%`, close: share,
    };
  },
  chess(sim) {
    const names = ['pawn', 'knight', 'bishop', 'rook', 'queen'], entry = sim.memory.length ? sim.memory[(sim.at || sim.memory.length) - 1] : { f: [], result: 0.5 }, count = names.map(() => 0);
    for (const x of entry.f) { const kind = (x < 0 ? -1 - x : x) >> 7; if (kind < 6) count[kind - 1] += x < 0 ? -1 : 1; }
    const v = sim.pieces(), sum = v.reduce((s, x, k) => s + x * count[k], 0), p = 1 / (1 + Math.exp(-sum)), { result } = entry, won = result === 1 ? 'White won' : result ? 'It was a draw' : 'Black won', more = names.map((name, k) => (count[k] ? `${Math.abs(count[k])} ${name}${Math.abs(count[k]) > 1 ? 's' : ''} ${count[k] > 0 ? 'more' : 'less'}` : '')).filter(Boolean).slice(0, 2).join(', ');
    return {
      layers: [{ name: 'white has', nodes: names.map((name, k) => ({ text: `${count[k] > 0 ? '+' : ''}${count[k]} ${name}` })) }, { name: 'white wins?', nodes: [{ text: two(p), fill: p }] }],
      wires: [names.map((_, i) => ({ i, j: 0, w: v[i], blame: (p - result) * count[i], tell: v[i].toFixed(1) }))], truth: ['the end', result === 0.5 ? 'draw' : result ? '1' : '0'], error: ['error', two(p - result)], at: STAGES(2),
      say: [`It has played a game against itself. We look at one position of it: ${more ? `white has ${more}` : 'both sides have the same pieces'}.`, 'Each count is taken times the worth of that piece, written on the line. All five are added up.', `The sum is squeezed to between 0 and 1. White wins with a chance of ${percent(p)}, it says.`,
        `${won}, so ${result} would be right. The error is ${two(p)} - ${result} = ${two(p - result)}.`, 'The error goes back to the pieces that one side had more of. The others are not to blame.', 'It does this for 400 positions from its last games. Little by little the queen gets the highest worth.'],
    };
  },
  maze(sim) {
    const n = sim.note; if (!n) return { layers: [{ name: 'square', nodes: [{ text: '1, 1' }] }, { name: '4 guesses', nodes: WAYS.map((text) => ({ text, fill: 0 })) }, { name: 'move', nodes: [{ text: '?' }] }], wires: [WAYS.map((_, j) => ({ i: 0, j, w: 0, blame: 0, tell: '0.00' })), WAYS.map((_, i) => ({ i, j: 0, w: 0, blame: 0 }))], truth: null, error: null, at: [{ to: 3 }], say: ['Every guess is zero. It knows nothing yet.'] };
    const old = n.before[n.way], place = `row ${n.at[0] + 1}, column ${n.at[1] + 1}`;
    return {
      layers: [{ name: 'square', nodes: [{ text: `${n.at[0] + 1}, ${n.at[1] + 1}` }] }, { name: '4 guesses', nodes: WAYS.map((text, k) => ({ text, fill: Math.max(0, most(k === n.way ? n.after : n.before[k])), right: k === n.way })) }, { name: 'move', nodes: [{ text: WAYS[n.way] }] }],
      wires: [WAYS.map((_, j) => ({ i: 0, j, w: n.before[j], blame: j === n.way ? n.worth - old : 0, tell: two(j === n.way ? n.after : n.before[j]), was: two(n.before[j]) })), WAYS.map((_, i) => ({ i, j: 0, w: i === n.way ? 1 : 0, blame: 0 }))],
      truth: ['it got', two(n.worth)], error: ['surprise', two(n.worth - old)], at: [{ to: 1 }, { to: 2 }, { to: 3 }, { to: 3, error: true }, { to: 3, error: true, back: 1 }, { to: 3, error: true, change: true }],
      say: [`Attempt ${sim.steps}: ${sim.how === 'goal' ? `it reached the goal in ${sim.path.length - 1} moves` : sim.how === 'pit' ? 'it fell into a pit' : 'it did not find the goal'}. We look at one move of it, from ${place}.`, `The table has four guesses for this square: ${WAYS.map((w, k) => `${w} ${two(n.before[k])}`).join(', ')}.`, `It went ${WAYS[n.way]}. ${n.before[n.way] === Math.max(...n.before) ? 'No other guess was higher.' : 'That was not the best guess. It was curious.'}`,
        `It got ${two(n.reward)}${n.over ? '' : `, and the next square promises ${two(n.worth - n.reward)}`}. Expected was ${two(old)}, so the surprise is ${two(n.worth - old)}.`, 'The surprise goes back to this one guess, and to no other.', `The guess moves by a share of the surprise, the learning rate ${sim.settings.rate}. It goes from ${two(old)} to ${two(n.after)}.`],
    };
  },
  tokens(sim) {
    const counts = new Map(); for (const p of sim.pieces) for (let i = 0; i + 1 < p.length; i++) { const key = `${p[i]} ${p[i + 1]}`; counts.set(key, (counts.get(key) || 0) + 1); }
    const top = [...counts].sort((a, b) => b[1] - a[1]).slice(0, 4), high = top[0] ? top[0][1] : 1, [a, b] = top[0] ? top[0][0].split(' ') : ['', ''], cut = sim.cut('king')[0], view = { layers: [], wires: [] };
    Object.assign(view, {
      layers: [{ name: 'pairs', nodes: top.map(([key, n]) => ({ text: `${key.replace(' ', '+')} ${n}`, fill: n / high })) }, { name: 'most common', nodes: [{ text: a + b }] }, { name: 'king', nodes: cut.map((text) => ({ text: text.replace('_', '') || '_' })) }],
      wires: [top.map(([, n], i) => ({ i, j: 0, w: i ? 0 : n, blame: 0 })), cut.map((_, j) => ({ i: 0, j, w: 0, blame: 0 }))], truth: null, error: null, at: [{ to: 1 }, { to: 2, run: true }, { to: 3, change: true }],
      say: ['It counts which two pieces stand side by side most often in the text. The sign _ marks the start of a word.', `The pair ${a} and ${b} stands there ${high} times, more often than any other. So it becomes one piece.`, ''],
      now: high, done: (was) => `All ${was.now} places are joined, and the list has one more piece. At the right you see how it now cuts "king". Then it counts again.`,
    });
    return view;
  },
  rag(sim) {
    const n = sim.now; if (!n) return { layers: [{ name: 'question', nodes: [{ text: '?' }] }, { name: 'notes', nodes: SHORT.slice(0, 5).map((text) => ({ text, fill: 0 })) }, { name: 'answer', nodes: [{ text: '?' }] }], wires: [first(5, 5).map((j) => ({ i: 0, j, w: 0, blame: 0 })), first(5, 5).map((i) => ({ i, j: 0, w: 0, blame: 0 }))], truth: null, error: null, at: [{ to: 1 }], say: ['Nothing was asked yet.'] };
    const all = sim.notes.map((text, i) => ({ i, alike: sim.available[i] ? sim.alike(n.question, text) : 0 })).sort((x, y) => y.alike - x.alike).slice(0, 4), got = n.found.map((f) => f.i), name = (i) => SHORT[i] || 'your note';
    return {
      layers: [{ name: 'question', nodes: [{ text: 'ask' }] }, { name: 'closest notes', nodes: all.map((x) => ({ text: name(x.i), fill: x.alike, right: got.includes(x.i) })) }, { name: 'answer', nodes: [{ text: n.answer === null ? 'none' : 'found' }] }],
      wires: [all.map((x, j) => ({ i: 0, j, w: x.alike, blame: 0, tell: percent(x.alike) })), all.map((x, i) => ({ i, j: 0, w: got.includes(x.i) ? 1 : 0, blame: 0 }))], truth: null, error: ['this is', n.right ? 'right' : 'wrong'], calm: n.right, at: [{ to: 1 }, { to: 2, run: true }, { to: 3 }, { to: 3, error: true }],
      say: [`The question: ${n.question}`, `It is compared with every note. The closest is about "${name(all[0].i)}", ${percent(all[0].alike)} alike.`, `It fetches the closest ${sim.settings.fetch === 1 ? 'note' : `${sim.settings.fetch} notes`} and answers from them: ${n.answer === null ? 'I do not know.' : n.answer}`,
        n.right ? 'That is right. Nothing in the model was changed for it. The answer stood in the notes.' : 'That is wrong. No weight changes because of it. Better notes, or another setting, would help.'],
    };
  },
  agent(sim) {
    const t = sim.trail[sim.trail.length - 1]; if (!t) return { layers: [{ name: 'goal', nodes: [{ text: 'goal' }] }, { name: 'think', nodes: [{ text: '?' }] }, { name: 'act', nodes: [{ text: '?' }] }, { name: 'look', nodes: [{ text: '?' }] }], wires: first(3, 3).map(() => [{ i: 0, j: 0, w: 1, blame: 0 }]), truth: null, error: null, at: [{ to: 1 }], say: ['No turn was taken yet.'] };
    const { task, over } = sim, need = /price of one (\w+)/.exec(t.think), answer = t.act === 'Answer', kind = need ? 'price' : answer ? 'finish' : 'sum';
    return {
      layers: [{ name: `goal ${sim.k + 1}`, nodes: [{ text: 'goal' }, ...sim.memory.slice(-3).map((m) => ({ text: m.thing, right: true, late: !!t && t.act !== 'Answer' && m === sim.memory[sim.memory.length - 1] }))] }, { name: 'think', nodes: [{ text: need ? `${need[1]}?` : answer ? 'done' : 'add up' }] }, { name: 'act', nodes: [{ text: kind === 'price' ? (/^No/.test(t.act) ? 'guess' : 'prices') : answer ? 'answer' : /^In/.test(t.act) ? 'in head' : 'sum' }] }, { name: 'look', nodes: [{ text: t.look.split(' ')[0] }] }],
      wires: [first(1 + Math.min(3, sim.memory.length), 4).map((i) => ({ i, j: 0, w: 1, blame: 0 })), [{ i: 0, j: 0, w: 1, blame: 0 }], [{ i: 0, j: 0, w: 1, blame: 0 }]], truth: null, error: over ? ['this is', over.right ? 'right' : 'wrong'] : null, calm: over && over.right,
      at: [{ to: 1 }, { to: 2, run: true }, { to: 3, run: true }, { to: 4, error: true }],
      say: [`The goal: ${task.goal}`, `It thinks: ${t.think}`, `It acts: ${t.act}.`, over ? (over.answer === null ? 'It has used up its turns and gives up.' : `It answers ${over.answer} coins. ${over.right ? 'That is right.' : `Right would be ${over.truth}.`}`) : `It looks at the result: ${t.look}. It keeps that in mind, and the next turn begins.`],
    };
  },
  tree(sim) {
    const root = sim.roots[0], nodes = [], lines = []; let at = 0;
    const place = (node, deep, from) => {
      const me = nodes.length; nodes.push({ deep, node });
      if (from !== undefined) lines.push([from, me]);
      if (node.yes) { place(node.yes, deep + 1, me); const middle = nodes.length; place(node.no, deep + 1, me); nodes[me].x = (nodes[me + 1].x + nodes[middle].x) / 2; } else nodes[me].x = at++;
    };
    place(root, 0);
    const open = nodes.filter((n) => !n.node.yes && n.node.ask), next = open.length ? open.reduce((a, b) => (b.node.ask.gain > a.node.ask.gain ? b : a)) : null, deepest = Math.max(...nodes.map((n) => n.deep));
    const drawn = nodes.map(({ x, deep, node }) => ({ x: (x + 0.5) / at, y: deepest ? deep / deepest : 0.5, text: node.yes ? `${node.ask.side ? '↑' : '→'} ${node.ask.at.toFixed(1)}?` : undefined, group: node.p > 0.5 ? 1 : 0, share: node.p, next: !!next && node === next.node, node }));
    const ask = next && next.node.ask, n = next ? next.node.list.length : 0, k = next ? next.node.list.filter((e) => e.label).length : 0, words = ask ? `${ask.side ? 'below' : 'left of'} ${ask.at.toFixed(2)}` : '';
    return {
      tree: { nodes: drawn, lines, deepest }, at: [{}, {}, {}, {}],
      say: next ? [`One field is still the most mixed: ${n} dots, ${k} orange and ${n - k} blue. It is ringed in the tree.`, 'It tries every place for a cut, across and up, and each time it looks how mixed the two halves would be.', `The best cut asks: is it ${words}? That leaves the two halves least mixed.`, ''] : ['Nothing is left to ask.'],
      done: () => 'The question goes into the tree, and the field is cut in two. The new fields get the colour that most of their dots have.',
    };
  },
  clusters(sim) {
    const join = sim.next === 'join', far = sim.scores().distance;
    return {
      clusters: true, at: [{}, {}], far,
      say: [join ? 'Every dot looks for the centre that is nearest to it.' : 'Every centre looks for the middle of the dots that joined it.', ''],
      done: (was) => (join ? `The centres have moved. The average distance goes from ${two(was.far)} to ${two(far)}.` : sim.finished ? 'No dot changed its group any more, so it is finished.' : `${sim.moved} dots joined another group than before.`),
    };
  },
};
// The network of the lesson about handwritten digits, and one picture that it gets wrong at the start. Not for the model that only remembers.
function seeDigits(model, e, batch = 16) {
  const conv = !!model.kernel; if (!conv && !model.w1) return null;
  const out = model.forward(e.x), { p } = out, right = e.label, ids = [right, ...[3, 8, 1, 0, 7].filter((d) => d !== right)].slice(0, 5), pixels = Array.from(e.x), error = Array.from(p, (v, k) => v - (k === right ? 1 : 0));
  const n = conv ? model.F : 6, H = conv ? 0 : model.b1.length, some = first(n, n), seen = conv ? some.map((f) => Math.max(...out.pooled.slice(f * 9, f * 9 + 9))) : some.map((j) => out.hidden[j]), top = Math.max(1e-6, ...seen);
  // for a filter its line stands for the nine places in which it looked: how much they speak for a digit, all together
  const speaks = (f, d) => { if (!conv) return model.w2[f * 10 + d]; let s = 0; for (let q = 0; q < 9; q++) s += out.pooled[f * 9 + q] * model.out[(f * 9 + q) * 10 + d]; return s; };
  const goes = (f) => { let s = 0; if (conv) { for (let a = 0; a < 9; a++) s += Math.abs(model.kernel[f * 9 + a]); return s / 9; } for (let i = 0; i < 64; i++) s += Math.abs(model.w1[i * H + f]); return s / 64; };
  const blame = (f) => ids.reduce((s, d) => s + error[d] * speaks(f, d), 0), share = p[right], says = highest(p);
  return {
    layers: [{ name: 'picture', nodes: [{ pixels }] }, { name: conv ? `${n} filters` : `6 of ${H}`, nodes: seen.map((v) => ({ v: v / top })) }, { name: '5 of 10', nodes: ids.map((d, k) => ({ text: `a ${d}`, fill: p[d], right: k === 0 })) }],
    wires: [some.map((f) => ({ i: 0, j: f, w: goes(f), blame: blame(f) })), some.flatMap((f) => ids.map((d, j) => ({ i: f, j, w: speaks(f, d), blame: error[d] * seen[f] })))], truth: ['right', String(right)], error: ['missing', two(1 - share)], at: STAGES(3),
    say: [`We follow one picture, a ${right}. Its 64 dots go in as 64 numbers.`, conv ? 'Each filter slides over the picture and looks for one kind of stroke. A bright one has found much of it.' : 'Each unit takes all 64 numbers times its weights and adds them up. Six of them are shown.', `Each digit gets a chance. It says ${says}, with ${percent(p[says])}. The ${right} gets ${percent(share)}.`,
      `It is a ${right}. That should have got 1 and got ${two(share)}, so ${two(1 - share)} is missing.`, BACK, ''],
    done(was) { return CHANGE(`${batch} pictures`, `The chance of ${right}`, was, this); }, now: `${(share * 100).toFixed(1)}%`, close: share, live: `The same ${right} goes through it after every correction. It now gets ${percent(share)}, and says ${says}.`,
  };
}
// River crossing and Tower of Hanoi. `view` is what useTrainer.js shows, `game` one of games.js. While it tries and studies this is the network,
// and while it practises the page of its notebook. What is said stands beside Pico already. { ...the view, part }, or null.
function seePuzzle(view, game) {
  const { kind, round, last, notes: K, step } = view, study = kind === 'study', e = study ? round.study && round.study.example : last, moves = game.puzzle.moves.map((_, m) => game.moveName(m).replace(/^With /, '').replace(' to ', ' → '));
  const items = (position) => position.map((s, i) => ({ text: `${game.itemName(i, position.length)}: ${game.symbolNames[s].slice(0, 4)}` }));
  if (kind === 'practice') {
    const p = last || round.practice[0], now = last ? Array.from(p.ratings) : moves.map(() => 0), known = last ? now.filter((_, m) => p.tried[m]) : [], best = known.length ? Math.max(...known) : null, worst = Math.max(1, ...known.map((v) => -v));
    const says = (m) => (last && p.tried[m] ? String(Math.round(-now[m])) : '?');
    return { layers: [{ name: 'position', nodes: items(p.position) }, { name: 'its notebook', nodes: moves.map((text, m) => ({ text: `${text}: ${says(m)}`, fill: last && p.tried[m] ? Math.min(1, 0.15 - now[m] / worst / 1.2) : 0, right: !!last && p.tried[m] && now[m] === best })) }],
      wires: [p.position.flatMap((_, i) => moves.map((__, j) => ({ i, j, w: last && j === p.move ? 1 : 0, blame: 0 })))], truth: null, error: last ? ['this try', `${says(p.move)} left`] : null, calm: !!last && now[p.move] === best, at: [{ to: 2, error: true }], say: ['Its notebook has a page for each position. It says how many moves are still needed after each choice.'], part: -1 };
  }
  if (!round.before || !round.before.answer || (e && !e.glow)) return null;
  const position = e ? e.position : view.position, A = moves.length, glow = e ? e.glow.notes[e.glow.notes.length - 1] : Array.from({ length: K }, () => 0), wanted = study && e ? e.wanted : null, blamed = study && step >= 2 && e && e.blame ? e.blame.notes[e.blame.notes.length - 1] : null;
  const some = [...glow.keys()].sort((a, b) => glow[b] - glow[a]).slice(0, 5).sort((a, b) => a - b), answer = (study && step >= 3 && round.after ? round.after : round.before).answer, share = wanted === null ? 0 : e.glow.moves[wanted];
  return {
    layers: [{ name: 'position', nodes: items(position) }, { name: `5 of ${K}`, nodes: some.map((n) => ({ v: glow[n] })) }, { name: 'its move', nodes: moves.map((text, m) => ({ text, fill: e ? e.glow.moves[m] : 0, right: wanted === m })) }],
    // a line to a note says how far it leaned that way after reading this piece
    wires: [position.flatMap((_, i) => some.map((n, j) => ({ i, j, w: e ? e.glow.notes[i][n] : 0, blame: blamed ? blamed[n] : 0 }))), some.flatMap((n, i) => moves.map((_, m) => ({ i, j: m, w: answer[n * A + m] * (e ? 0.2 + glow[n] : 0.2), blame: blamed ? blamed[n] * Math.abs(e.glow.moves[m] - (m === wanted ? 1 : 0)) : 0 })))],
    truth: wanted === null ? null : ['notebook', moves[wanted]], error: wanted === null ? null : ['missing', two(1 - share)], at: [{ to: 3, error: study && step >= 1 }, { to: 3, error: true }, { to: 3, error: true, back: true }, { to: 3, error: true, change: true }],
    say: ['The network reads the position piece by piece, from note to note. The last note picks the move.'], part: study && e ? Math.min(step, 3) : -1,
  };
}
const SHORT = ['library', 'Sunday', 'pool price', 'dogs', 'school bus', 'doctor', 'baker', 'market', 'mayor', 'castle', 'bicycles', 'festival'];
for (const key of ['maze', 'chess', 'rag', 'agent']) SEE[key].early = true;

module.exports = { SEE, seeDigits, seePuzzle };
