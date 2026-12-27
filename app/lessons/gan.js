const { Gan, SHAPES } = require('../core/gan');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'gan', name: 'Forger and detective', level: 5, kind: 'GAN',
  about: 'One network makes fakes, the other tries to catch them. Watch both get better, and sometimes fall apart.',
  steps: 800, stepName: 'round', speed: 3, markEvery: 20,
  create: (settings, seed) => new Gan(settings, seed),
  defaults: { shape: 'four', rate: 0.003, balance: 1 },
  settings: [
    { key: 'shape', name: 'What the real dots look like', short: 'Real dots', options: SHAPES },
    { key: 'balance', name: 'Detective lessons in each round', short: 'Detective lessons', values: [1, 3, 5], help: 'How often the detective studies for each time the forger does.' },
    { key: 'rate', name: 'Learning rate', values: [0.0003, 0.001, 0.003, 0.01, 0.03], help: 'For both. Two networks chasing each other are easily upset, so this matters more than usual.' },
  ],
  measures: [
    { key: 'apart', name: 'How far apart real and fake are', main: true, better: 'low', format: (v) => v.toFixed(2), share: (v) => Math.min(1, v), about: 'Compares the two crowds of dots as a whole. Zero would mean they cannot be told apart. Two crowds drawn from the same place still score about 0.05 to 0.15, by luck.' },
    { key: 'covered', name: 'Real places the forger can copy', better: 'high', format: percent, share: (v) => v, about: 'The share of real dots with a fake close by. If this stays low, the forger has settled for copying only a part.' },
    { key: 'caught', name: 'Right calls by the detective', better: 'high', format: percent, share: (v) => v, about: 'On half real and half fake dots. 50% is a coin toss, which is what a perfect forger would force on it.' },
  ],
  status(sim) {
    if (!sim.steps) return 'Neither has learned anything. The fakes (orange) sit in a heap, and the detective guesses.';
    const { covered, caught } = sim.scores();
    return `Round ${sim.steps}. The detective is right ${percent(caught)} of the time. The forger can copy ${percent(covered)} of the places where real dots are.`;
  },
  watch: 'Blue dots are real. Orange dots are fakes, made by the forger out of random numbers. The background is the opinion of the detective: blue where it believes a dot is real, orange where it smells a fake. The forger never sees a real dot. It only learns from what the detective thinks.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not started yet', good: true, text: 'Press Train, then come back.' };
    if (now.apart < 0.2 && now.covered > 0.8) return { name: 'A good forger', good: true, text: 'The fakes lie where the real dots are. Keep going and they may drift away and come back. The two never quite settle.' };
    if (now.covered < 0.6 && sim.steps >= 300) return { name: 'Copying only a part', good: false, text: 'Many real places have no fakes. The forger found something that works and stays with it. This is called mode collapse. More rounds, or a lower learning rate, often help.' };
    if (now.caught > 0.85 && sim.steps >= 300) return { name: 'The detective is winning', good: false, text: 'It catches nearly everything. If it is too sure of itself, the forger learns little from it. Try fewer detective lessons.' };
    return { name: 'Still fighting', good: true, text: 'The fakes are on their way. This kind of training goes up and down, so look at the trend and not at one moment.' };
  },
  ideas: [
    { term: 'Making, not judging', say: 'So far every network looked at something and gave an answer. This one makes something new. Give it random numbers and it turns them into a dot, a face, or a voice. Such networks are called generative.', picture: { kind: 'flow', boxes: ['random numbers', 'forger', 'something new'], note: 'new things out of random numbers' }, see: 'Watch: every orange dot was made by the forger.' },
    { term: 'Two rivals', say: 'How do you teach a network to make something good, when nobody can say exactly what good means? Let a second network be the judge. One forges, the other hunts for forgeries.', picture: { kind: 'flow', boxes: ['forger', 'fake', 'detective', 'caught?'], note: 'the judge is a network too' }, see: 'Watch: orange fakes against blue real dots.' },
    { term: 'Taking turns', say: 'First the detective studies real dots and fakes, and learns to tell them apart. Then the forger changes its weights so that its fakes look more real to the detective. Round after round, both improve.', picture: { kind: 'flow', boxes: ['detective learns', 'forger learns', 'detective learns'], note: 'one round after another' }, see: 'Watch: One step plays a single round.' },
    { term: 'Learning through the rival', say: 'The forger never sees a real dot. It only learns which way to push each fake so that the detective trusts it more. The blame passes backwards through the detective and into the forger.', picture: { kind: 'flow', boxes: ['forger', 'fake', 'detective', 'doubt'], backwards: true, note: 'the doubt travels back to the forger' }, see: 'Watch: fakes drift towards the blue background.' },
    { term: 'Copying only a part', say: 'A lazy forger who finds one trick that works may use it again and again. If it copies just one of four clouds, every fake looks fine, yet three clouds are missing. This is called mode collapse.', picture: { kind: 'dots', dots: [[-0.6, 0.6, 0], [-0.5, 0.5, 0], [0.6, 0.6, 0], [0.5, 0.5, 0], [-0.6, -0.6, 0], [-0.5, -0.5, 0], [0.6, -0.6, 0], [0.5, -0.5, 0]], movers: [[[-0.2, 0], [0.55, 0.62], 1], [[0, 0.1], [0.48, 0.55], 1], [[0.2, -0.1], [0.62, 0.5], 1]], note: 'three clouds are ignored' }, see: 'Scores: real places the forger can copy.' },
    { term: 'It never settles', say: 'In other lessons the error goes down and stays down. Here each side makes the task harder for the other, so scores go up and down for ever. A good moment can be followed by a bad one.', picture: { kind: 'dots', dots: [[-0.9, 0.2, 0], [-0.7, 0.5, 0], [-0.5, 0.1, 0], [-0.3, -0.3, 0], [-0.1, 0.2, 0], [0.1, 0.45, 0], [0.3, 0, 0], [0.5, -0.35, 0], [0.7, 0.1, 0], [0.9, 0.35, 0]], note: 'up and down, round after round' }, see: 'Scores: follow the bars over time.' },
    { term: 'What it is used for', say: 'Networks like these have made faces of people who do not exist, and turned sketches into photos. That is useful and fun, and it is also why you should not trust every picture you see.', picture: { kind: 'cards', count: 8, note: 'which one is real?' }, see: 'Test yourself in the Quiz.' },
  ],
  notes: [
    { question: 'How do you know that a forger is good?', text: ['The error of each network says little, because it depends on how good the other one is. So this lesson compares the two crowds of dots directly, and checks how many of the real places have a fake close by.'],
      decision: 'Judge a GAN from outside, by what it makes, and not by its own error.' },
    { question: 'Which learning rate?', text: ['This is where GANs are touchy. Share of the real places covered after 800 rounds with four clouds, middle of 6 runs:'],
      bar: 'real places covered', rows: [['0.0003', '59%, still on its way', 0.593, false], ['0.001', '53%, still on its way', 0.527, false], ['0.003', '97%, but 54% in the worst run', 0.967, true], ['0.01', '81%, and nothing at all in the worst run', 0.813, false], ['0.03', 'falls apart in every run', 'failed', false]],
      decision: '0.003. The space between too slow and falling apart is much narrower than in the other lessons.', tryIt: [['Try 0.03', { rate: 0.03 }], ['Try 0.0003', { rate: 0.0003 }]] },
    { question: 'Should the detective study more often?', text: ['A better detective gives better advice, up to a point. Real places covered after 800 rounds, middle of 6 runs, and the worst run:'],
      bar: 'real places covered, middle run', rows: [['1 lesson a round', '97%, worst 54%', 0.967, true], ['3 lessons a round', '97%, worst 91%', 0.967, false], ['5 lessons a round', '97%, worst 89%', 0.967, false]],
      decision: '3 is steadier. The lesson starts with 1, because it is faster on a phone and shows more of the struggle.', tryIt: [['Try 3 lessons', { balance: 3 }]] },
    { question: 'Why dots and not faces?', text: ['The networks that make faces have millions of weights and train for days. With dots, both networks have about 700 weights each, and you can see everything at once: what is real, what is fake, and what the detective thinks everywhere.'],
      decision: 'Dots. The struggle between the two networks is the same, and it fits on a phone.' },
  ],
  quiz: [
    q('Making, not judging', 'What goes into the forger?', 'Random numbers', 'Different random numbers give different fakes.', ['A real dot to copy', 'The forger never sees a real dot.'], ['The verdict of the detective', 'That is used to correct it, but it is not what it makes fakes from.'], ['A label for each dot', 'There are no labels. It starts from random numbers.']),
    q('Two rivals', 'What is the task of the detective?', 'To tell real examples from fakes', 'Its opinion is what teaches the forger.', ['To make better fakes', 'That is the forger.'], ['To choose the learning rate', 'A person chooses that before training.'], ['To draw the real examples', 'The real examples exist already. It only judges.']),
    q('Learning through the rival', 'How does the forger know which way to change a fake?', 'From which way would make the detective trust it more', 'The blame passes back through the detective to the forger.', ['By looking at the nearest real dot and moving the fake towards it', 'It has no access to real dots.'], ['By trying every possible place', 'It follows the slope, one small correction at a time.'], ['A person corrects each fake', 'No person is involved. The verdict of the detective guides it.']),
    q('Taking turns', 'The detective is right 50% of the time, and the fakes look like the real thing. What does that mean?', 'The forger is so good that the detective can only guess', 'A coin toss is the best it can do when both look the same.', ['The detective has been switched off, so half of its answers are missing', 'It still judges. It simply cannot tell any more.'], ['Half of the fakes are real', 'No fake is real. They are only hard to tell apart.'], ['The detective is always wrong', 'Always wrong would be 0%. At 50% it is guessing.']),
    (r) => { const n = between(r, 3, 6); return q('Copying only a part', `Real dots form ${n} clouds. All fakes lie in one of them. What is this called?`, 'Mode collapse', `Each fake may look fine, but ${n - 1} of the ${n} clouds are missing.`, ['Overfitting', 'That is learning the training examples by heart. Here variety is missing.'], ['A perfect forger', 'A perfect forger would cover all the clouds.'], ['A broken detective', 'The detective may work well. The forger has settled on one trick.']); },
    q('It never settles', 'Why do the scores keep going up and down?', 'Each network keeps changing the task of the other', 'When one improves, life gets harder for the other.', ['The real dots keep moving', 'The real shape stays the same throughout.'], ['The phone runs out of memory', 'The networks stay the same size. The swinging is part of the game.'], ['The learning rate goes up and down by itself all the time', 'It is fixed. The two networks keep moving each other.']),
    q('What it is used for', 'What should you learn from the existence of such networks?', 'That a convincing picture is no proof that something happened', 'Look for where it comes from, not only at how real it looks.', ['That all pictures are fake', 'Most are not. The point is that looks alone cannot tell you.'], ['That networks understand people', 'It has learned what faces look like. That is not understanding.'], ['That fakes are always easy to spot, once you know how they are made', 'Good fakes are not. That is exactly the point.']),
  ],
};
