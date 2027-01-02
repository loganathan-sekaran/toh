// How long a model trains, and from how many examples each of its corrections is made. Both are settings like the others, and the
// same in every lesson that has them: lessons/index.js adds them. What a lesson begins with stays as it was.
//   steps  corrections (or games, or attempts) in one training     batch  examples for one correction, 0 for all of them
//   data    how many examples there are to learn from. Without it there are always new ones, and then there are no epochs
const { ALL } = require('./digit-pictures');
const { WORDS } = require('./letters');
const { SENTENCES } = require('./nextword');

const around = (n) => [n / 4, n / 2, n, 2 * n, 4 * n];
const HAS = {
  line: { steps: [25, 50, 100, 200, 400], batch: [1, 3, 10, 0], first: 0, data: (s) => s.houses, one: 'house', many: 'houses' },
  boundary: { batch: [1, 4, 24, 60, 120], first: 24, data: () => 120, one: 'dot', many: 'dots' },
  flowers: { batch: [1, 4, 16, 50, 100], first: 16, data: () => 100, one: 'flower', many: 'flowers' },
  squeeze: { batch: [1, 4, 16, 64], first: 16, data: (s) => Math.floor(ALL.filter((e) => e.label < s.digits).length * 0.8), one: 'picture', many: 'pictures' },
  letters: { batch: [1, 4, 8, 32], first: 8, data: (s) => Math.round(new Set(WORDS[s.words].list).size * 0.85), one: 'word', many: 'words' },
  meanings: { batch: [1, 4, 12, 48], first: 12, data: (s) => Math.round(s.sentences * 5), one: 'word', many: 'words' },
  mood: { batch: [1, 8, 32, 200], first: 8, data: () => 200, one: 'sentence', many: 'sentences' },
  attention: { batch: [1, 8, 32], first: 8, one: 'example', many: 'examples' },
  maze: {}, chess: { steps: [50, 100, 200, 400] },
  gan: { batch: [8, 32, 64], first: 32, one: 'dot', many: 'dots' },
  diffusion: { batch: [16, 64, 128], first: 64, one: 'dot', many: 'dots' },
  nextword: { batch: [4, 16, 64], first: 16, data: () => SENTENCES.reduce((n, s) => n + s.split(' ').length + 1, 0), one: 'place in the text', many: 'places in the text' },
  digits: { steps: around(600), batch: [1, 4, 16, 64], first: 16, data: (s) => s.examples, one: 'picture', many: 'pictures' },
};
const plural = (n, one, many) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;
// How often each example is used on average, or null where there are always new ones.
function epochsOf(key, s) { const { data } = HAS[key] || {}; if (!data) return null; const all = data(s); return (s.steps * (s.batch ? Math.min(s.batch, all) : all)) / all; }
const lengthWords = (key, name, s, steps = s.steps) => { const epochs = epochsOf(key, { ...s, steps }), n = epochs === null ? 0 : epochs < 1 ? Number(epochs.toFixed(1)) : Math.round(epochs); return `${plural(steps, name, `${name}s`)}${epochs === null ? '' : ` = ${n} ${n === 1 ? 'epoch' : 'epochs'}`}`; };
const batchWords = (key, s, batch = s.batch) => { const { data, one, many } = HAS[key]; return batch ? plural(batch, one, many) : `all ${plural(data(s), one, many)}`; };

// The settings of one lesson, in the form in which lessons give theirs, and the values it begins with. `steps` and `name` as in the lesson.
function lengthSettings(key, steps, name) {
  const has = HAS[key];
  if (!has) return { settings: [], defaults: {} };
  const epochs = !!has.data, settings = [{ key: 'steps', name: epochs ? 'Training length (epochs)' : 'Training length', short: 'Length', values: has.steps || around(steps), show: (v, s) => lengthWords(key, name, s, v),
    help: epochs ? 'One epoch is as many examples as there are to learn from. Too short, and it has not learned enough. Too long, and it can begin to learn its examples by heart.' : `Too short, and it has not learned enough. After a while, more ${name}s change little.${has.batch ? ' It gets new examples all the time, so there are no epochs here.' : ''}` }];
  if (has.batch) settings.push({ key: 'batch', name: 'Batch size', short: 'Batch', values: has.batch, show: (v, s) => batchWords(key, s, v), help: 'How many examples are averaged for one correction. Few make it restless, because each one pulls its own way. Many make it steady, and each correction takes longer.' });
  return { settings, defaults: { steps, ...(has.batch ? { batch: has.first } : {}) } };
}
const stepsOf = (lesson, settings) => (settings && settings.steps) || lesson.steps;

module.exports = { HAS, batchWords, epochsOf, lengthSettings, lengthWords, stepsOf };
