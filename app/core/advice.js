// What may have gone wrong in a training, and what to change next. It looks at how the score went while the model learned, at the test,
// at how well it does on its own examples, and at the settings. How often the advice helps is measured by scripts/measure-advice.js.
// Each advice is { issue, why, change } where `change` holds the settings to try next, or null when nothing can be changed.
const { BY_KEY } = require('../lessons');
const { compare } = require('./exam');
const VALUES = require('../setting-values');

// The course of a training in three numbers. All are shares of what was won from the start to the end:
//   rising  how much was still won in the last part     shaky  how much it jumps about from one score to the next
//   broken  it ended no better than it began
// The score that is looked at is the error where a lesson keeps one: it moves before the accuracy does.
function shapeOf(marks, main) {
  const error = ['loss', 'choices'].find((key) => marks[0] && marks[0][key] !== undefined), key = error || main.key, better = error ? 'low' : main.better;
  const list = marks.map((m) => m[key]), flip = better === 'low' ? 1 : -1, mean = (a, b) => { const part = list.slice(Math.floor(a * list.length), Math.max(Math.floor(a * list.length) + 1, Math.ceil(b * list.length))); return flip * part.reduce((s, v) => s + v, 0) / part.length; };
  if (list.length < 5) return null;
  if (list.some((v) => !Number.isFinite(v)) || Math.abs(list[list.length - 1]) > 1e3) return { rising: 0, shaky: 1, broken: true };
  const won = mean(0, 0) - mean(0.85, 1), late = list.slice(list.length >> 1); let jumps = 0;
  for (let i = 1; i < late.length; i++) jumps += Math.abs(late[i] - late[i - 1]);
  if (won <= 0.02 * Math.abs(list[0] || 1)) return { rising: 0, shaky: 1, broken: true };
  return { rising: Math.max(0, (mean(0.55, 0.7) - mean(0.85, 1)) / won), shaky: jumps / Math.max(1, late.length - 1) / won, broken: false };
}

// Which setting makes a model larger, and which one gives it more to learn from.
const LARGER = { boundary: ['units', 'layers'], squeeze: ['code'], letters: ['memory'], meanings: ['size'], attention: ['size'], nextword: ['units'], tree: ['questions'], hanoi: ['notes'], river: ['notes'] };
const MORE = { line: ['houses'], digits: ['examples'], meanings: ['sentences'] };
const OWN = { digits: VALUES.digits, river: VALUES.puzzles, hanoi: VALUES.puzzles };
const valuesOf = (lesson, key) => { if (OWN[lesson]) return OWN[lesson][key]; const s = BY_KEY[lesson].settings.find((one) => one.key === key); return s && (s.options ? Object.keys(s.options) : s.values); };
// What a setting is called, and the learning rate that a lesson begins with.
const OTHER = { model: 'model', rate: 'learning rate', examples: 'number of pictures', moved: 'moved copies', steps: 'training length', batch: 'batch size', curiosity: 'curiosity', practiceMoves: 'practice moves', notes: 'network memory', studySteps: 'corrections in each study' };
const nameOf = (lesson, key) => { const s = BY_KEY[lesson] && BY_KEY[lesson].settings.find((one) => one.key === key); return (s ? s.short || s.name : OTHER[key] || key).toLowerCase().replace(/"/g, ''); };
const usual = (lesson) => (BY_KEY[lesson] ? BY_KEY[lesson].defaults.rate : lesson === 'digits' ? 0.1 : 0.01);
// The value next to the one that is set, `by` places further on, or undefined at the end of the list. All of them (0) is the largest batch.
function next(lesson, settings, key, by) { const list = valuesOf(lesson, key); if (!list) return undefined; const at = list.indexOf(settings[key]); return at < 0 ? undefined : list[at + by]; }

// What only one lesson knows about its own settings. [condition, issue, why, change]
const KNOWS = {
  line: (s) => [
    [s.model === 'average', 'The model is too simple', 'It says the same price for every house and does not look at the size.', { model: 'neuron' }],
    [s.model === 'nearest', 'It copies the luck', 'It takes the price of the nearest house, with all the luck that was in it. A line averages the luck away.', { model: 'neuron' }]],
  flowers: (s) => [[s.inputs === 'sepals', 'It looks at the wrong thing', 'Two kinds have much the same sepals. No model can tell apart what the measurements do not.', { inputs: 'petals' }]],
  tree: (s, r) => [
    [s.mistakes === 'some' && s.trees === 1 && s.questions > 7, 'It learns the mistakes too', 'With so many questions it gives every wrong label a field of its own. Several trees that vote are harder to fool.', { trees: 25 }],
    [s.questions < 7, 'Too few questions', 'Its fields are still coarse.', { questions: 7 }],
    [s.trees < 25 && r.accuracy < 0.97, 'One tree is easily fooled', 'Wrong labels pull a single tree off the track. Many trees that vote even this out.', { trees: 25 }]],
  clusters: (s, r) => [
    [s.k < s.groups, 'Too few centres', 'Some centres have to cover more than one group. Let them begin far apart as well, so that none gets stuck.', { k: s.groups, start: 'spread' }],
    [s.k > s.groups, 'Too many centres', 'A real group was cut into pieces. Let them begin far apart as well, so that none gets stuck.', { k: s.groups, start: 'spread' }],
    [s.start === 'random' && r.accuracy < 0.95, 'It got stuck', 'Two centres began in the same group and share it. Let them begin far apart.', { start: 'spread' }]],
  letters: (s) => [[s.model !== 'rnn', 'Its memory is too short', 'It sees only the last one or two letters. The recurrent network remembers the whole word.', { model: 'rnn' }]],
  mood: (s, r) => [[s.model === 'words' && r.accuracy < 0.95, 'The model is too simple', 'It weighs single words, so it cannot understand "not good". Let it look at pairs of words.', { model: 'pairs' }]],
  attention: (s) => [[s.model === 'even', 'It cannot choose', 'It looks at everything equally. Let it learn where to look.', { model: 'learned' }]],
  nextword: (s, r) => [[s.context < 3 && r.accuracy < 1, 'It cannot look back far enough', 'After "is" it has to know which country was asked about, and that word stands further back.', { context: 3 }]],
  maze: (s, r) => [
    [r.accuracy === 0 && s.curiosity > 0.3, 'Too much curiosity', 'It walks about at random and seldom uses what it knows.', { curiosity: 0.1 }], [r.accuracy < 1 && s.patience < 0.9, 'Too little patience', 'The news of the goal fades before it has reached the start.', { patience: 0.9 }]],
  diffusion: (s) => [[s.turns < 10, 'Too few turns', 'In one leap it can only guess the middle of everything. Let it take the noise away in small turns.', { turns: 10 }]],
  rag: (s) => [
    [s.library === 'half', 'The library has gaps', 'The model can only find what is there.', { library: 'all' }], [s.match === 'words', 'It misses other words for the same thing', 'A physician is a doctor. Let it search by meaning.', { match: 'meaning' }],
    [s.honest === 'no', 'It answers without a source', 'Two questions have no fitting note, and it answers all the same.', { honest: 'yes' }]],
  agent: (s, r) => [
    [s.tools !== 'both', 'It lacks a tool', 'Without the price list it has to guess, and without the calculator it slips.', { tools: 'both' }], [s.limit < 6, 'It is stopped too early', 'A longer list of things to buy needs more turns.', { limit: 6 }],
    [s.memory < 3 && r.accuracy < 1, 'It forgets', 'With three things to buy, the first price is gone before it can add up.', { memory: 3 }]],
  digits: (s) => [[s.model === 'dense', 'The model does not suit pictures', 'It learns each place separately. Filters are used everywhere.', { model: 'conv' }]],
  hanoi: (s, r) => [[s.model !== 'reader' && r.accuracy < 0.95, 'It remembers, but finds no rule', 'This model keeps single positions. The note reader has to find a rule that holds for every height.', { model: 'reader' }]],
  tokens: (s) => [[s.pieces < 100, 'Too few joins', 'Common words are still in pieces.', { pieces: 100 }]],
};

// At most three pieces of advice, the most likely one first. `best` is the best model so far, when it is better than this one.
function adviceOf(lesson, { settings, result, shape }, best = null, standard = null) {
  const out = [], add = (issue, why, change) => { if (change && Object.values(change).some((v) => v === undefined)) return; if (!out.some((a) => a.issue === issue || JSON.stringify(a.change) === JSON.stringify(change))) out.push({ issue, why, change }); };
  const up = (key, by = 1) => next(lesson, settings, key, by), { rising = 0, shaky = 0, broken = false } = shape || {}, gap = result.own === null || result.own === undefined ? 0 : result.own - result.accuracy;
  // a model of their own that did better is the best advice there is
  if (best && compare(lesson, best, result) > 0) {
    const off = Object.keys(settings).filter((key) => best.settings[key] !== undefined && settings[key] !== best.settings[key]);
    const names = off.map((key) => nameOf(lesson, key)), back = Object.fromEntries(off.map((key) => [key, best.settings[key]]));
    if (off.length === 1) add(`"${names[0]}" made it worse`, 'It is the only thing that is different from your best model so far.', back);
    else if (off.length) add('Several things changed at once', `Your best model so far has another ${names.map((n) => `"${n}"`).join(', ')}. Go back to it, and change one thing at a time: then you see what each of them does.`, back);
  }
  for (const [is, issue, why, change] of (KNOWS[lesson] ? KNOWS[lesson](settings, result) : [])) if (is) add(issue, why, change);
  const trains = shape && settings.rate !== undefined && !(BY_KEY[lesson] && settings.model === 'nearest');
  if (trains) {
    const careful = settings.rate < usual(lesson);
    if (broken && careful) add('It has hardly begun', 'The steps are so small that nothing has changed yet. Take larger ones.', { rate: up('rate') });
    else if (broken) add('The learning rate is too high', 'The score did not get better from start to end: each step jumped over the goal. Take smaller steps.', { rate: up('rate', -1) });
    else if (rising > 0.06) {
      add('It was still learning when it stopped', `In the last part of the training the score was still getting better.`, { steps: up('steps') });
      add('The learning rate may be too low', 'Larger steps would get there sooner.', { rate: up('rate') });
    }
    if (gap > 0.06) { for (const key of MORE[lesson] || []) add('Too few examples', 'It does clearly better on its own examples than in the test: it has learned them by heart (overfitting). More examples help the most.', { [key]: up(key) }); if (!MORE[lesson]) add('It learns its examples by heart', 'It does clearly better on its own examples than in the test (overfitting). More examples would help the most, but there are no more here. So do not trust the score on its own examples.', null); }
    if (!broken && rising <= 0.06 && result.accuracy < 0.95) for (const key of LARGER[lesson] || []) add('The model may be too small', 'The score has stopped getting better, and it is not good yet (underfitting). Give it more room.', { [key]: up(key) });
    if (!broken && shaky > 0.05) { if (settings.batch) add('The batch is small', 'The score jumps up and down: a few examples pull it one way, and the next ones another way. Average more of them.', { batch: up('batch') }); add('The learning rate may be too high', 'The score jumps up and down. Smaller steps make it calmer.', { rate: up('rate', -1) }); }
  }
  // nothing stands out: then only a comparison can tell. `standard` are the standard settings, if they were not trained yet
  if (!out.length && standard && Object.keys(standard).some((key) => settings[key] !== standard[key])) add('There is nothing to compare with yet', 'Train the standard settings as well. Then you see whether your changes made it better.', standard);
  return out.slice(0, 3);
}

module.exports = { adviceOf, nameOf, next, shapeOf, valuesOf };
