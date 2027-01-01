const { Diffusion } = require('../core/diffusion');
const { SHAPES } = require('../core/gan');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'diffusion', name: 'From noise to picture', level: 5, kind: 'Diffusion model',
  about: 'A network learns to take noise away. Give it nothing but noise, and a shape comes out. Most picture makers of today work like this.',
  steps: 800, stepName: 'correction', speed: 3, markEvery: 20,
  create: (settings, seed) => new Diffusion(settings, seed),
  defaults: { shape: 'heart', turns: 10, rate: 0.003 },
  settings: [
    { key: 'shape', name: 'What the real dots look like', short: 'Real dots', options: SHAPES },
    { key: 'turns', name: 'Turns from noise to picture', short: 'Turns', values: [1, 3, 10, 30], help: 'In how many small turns the noise is taken away. It changes how new dots are made, not what is learned.' },
    { key: 'rate', name: 'Learning rate', values: [0.0003, 0.001, 0.003, 0.01, 0.03], help: 'How far the weights move in each correction.' },
  ],
  measures: [
    { key: 'fits', name: 'New dots that fit', main: true, better: 'high', format: percent, share: (v) => v, about: 'The share of new dots that have a real dot close by. A dot in an empty place is a mistake that you can see.' },
    { key: 'covered', name: 'Real places it can make', better: 'high', format: percent, share: (v) => v, about: 'The share of real dots with a new dot close by. If this were low, it would make only a part of the shape.' },
    { key: 'apart', name: 'How far apart real and new are', better: 'low', format: (v) => v.toFixed(2), share: (v) => Math.min(1, v), about: 'Compares the two crowds of dots as a whole, as in Forger and detective. Two crowds from the same place still score about 0.05 to 0.15, by luck.' },
  ],
  status(sim) {
    if (!sim.steps) return 'It has learned nothing yet. The new dots (orange) are still scattered like noise.';
    const { fits, covered } = sim.scores();
    return `Correction ${sim.steps}. ${percent(fits)} of the new dots fit, and they reach ${percent(covered)} of the real places.`;
  },
  watch: 'Blue dots are real. Orange dots are new: each began as noise and was moved turn by turn. Move the slider to go back to the noise and see them travel. Nobody tells the network where the shape is. It only learns to guess the noise.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not started yet', good: true, text: 'Press Train, then come back.' };
    if (s.turns === 1) return { name: 'All in one leap', good: false, text: 'One turn is not enough. From pure noise it can only guess the middle of everything. Choose more turns in Design.' };
    if (now.fits > 0.65 && now.covered > 0.7) return { name: 'A good maker', good: true, text: 'Most new dots lie on the shape, and no large part is missing. More training makes the edges sharper.' };
    if (sim.steps >= 600 && s.rate < 0.001) return { name: 'Learning slowly', good: false, text: 'The corrections are very small. Train for longer, or choose a higher learning rate.' };
    return { name: 'Still blurry', good: true, text: 'The shape is there, and its edges are not sharp yet. It usually helps to train on.' };
  },
  ideas: [
    { term: 'Spoiling is easy', say: 'Take a photo and sprinkle a little noise over it, like snow on an old television. Do it again and again, and at last only noise is left. Anybody can spoil a picture in this way. The question is how to go back.', picture: { kind: 'flow', boxes: ['photo', 'some noise', 'more noise', 'only noise'], note: 'from a picture to noise' }, see: 'Watch: the slider goes back to the noise.' },
    { term: 'Guessing the noise', say: 'The network sees a spoiled picture and guesses the noise in it. We mixed that noise in ourselves, so we know the right answer. No person has to write a label. If we added eight and it guesses five, it is three too low. Every wrong guess becomes a small correction.', picture: { kind: 'flow', boxes: ['spoiled picture', 'network', 'guessed noise', 'compare'], note: 'the answer is known, because we made it' }, see: 'Watch: One step makes a single correction.' },
    { term: 'Starting from nothing', say: 'Now comes the trick. Give the trained network pure noise, with no picture in it. It guesses what might be noise, and a little of that is taken away, which is called denoising. After several turns, a picture stands there that nobody has ever seen.', picture: { kind: 'flow', boxes: ['only noise', 'a hint', 'a shape', 'a new picture'], note: 'from noise to a picture' }, see: 'Watch: follow one orange dot with the slider.' },
    { term: 'Many small turns', say: 'Why not in one leap? From pure noise the first guess is only a blurry average of everything. After a small turn the next guess is easier, because a little of the shape is there already. So many small turns give sharper pictures than one.', picture: { kind: 'bars', labels: ['1 turn', '3 turns', '10 turns'], from: [0.03, 0.03, 0.03], to: [0.05, 0.68, 0.73], note: 'new dots that fit' }, see: 'Design: try a single turn.' },
    { term: 'Other noise, other picture', say: 'The noise at the start decides what comes out. The same noise gives the same picture, and new noise gives a new one. That is why a picture maker shows you four different pictures for one wish.', picture: { kind: 'cards', count: 4, note: 'four starts, four pictures' }, see: 'Watch: every dot began at a place of its own.' },
    { term: 'Calmer than two rivals', say: 'The forger and the detective pushed each other around. Here there is only one network with one clear task, so the training is calm. It also copies all parts of the data more often. The price is time, because every picture needs many turns.', picture: { kind: 'bars', labels: ['forger, worst run', 'this one, worst run'], from: [0.05, 0.05], to: [0.32, 0.75], note: 'real places reached, with a heart' }, see: 'Scores: the bars settle down here.' },
    { term: 'From dots to photos', say: 'A dot has two numbers, and a photo has millions. The idea stays the same. Large models first squeeze the photo into fewer numbers, take the noise away there, and draw the photo again at the end. That saves a great deal of work.', picture: { kind: 'flow', boxes: ['noise', 'few numbers', 'clean numbers', 'photo'], note: 'the noise is taken away in the small' }, see: 'Test yourself in the Quiz.' },
  ],
  notes: [
    { question: 'How many turns?', text: ['The number of turns changes nothing in the training, only how new dots are made. A heart after 800 corrections, middle of 6 runs:'],
      bar: 'new dots that fit', rows: [['1 turn', '3%, all in one heap', 0.033, false], ['3 turns', '68%', 0.683, false], ['10 turns', '73%', 0.733, true], ['30 turns', '68%, three times the work', 0.683, false]],
      decision: '10. A single turn fails, and beyond ten nothing is won with so small a network.', tryIt: [['Try 1 turn', { turns: 1 }], ['Try 30 turns', { turns: 30 }]] },
    { question: 'Which learning rate?', text: ['One network with one clear task is forgiving. A heart after 800 corrections, middle of 6 runs:'],
      bar: 'new dots that fit', rows: [['0.0003', '33%, still on its way', 0.333, false], ['0.001', '51%, still on its way', 0.508, false], ['0.003', '73%', 0.733, true], ['0.01', '72%', 0.717, false], ['0.03', '69%', 0.692, false]],
      decision: '0.003. Unlike in Forger and detective, ten times as much still works.', tryIt: [['Try 0.03', { rate: 0.03 }], ['Try 0.0003', { rate: 0.0003 }]] },
    { question: 'Noise, or a forger and a detective?', text: ['Both lessons can copy the same shapes. This is the worst of 6 runs of each after 800 rounds or corrections, because the worst run is the one that disappoints.'],
      bar: 'real places reached, worst run', rows: [['Heart, forger', '32%', 0.32, false], ['Heart, noise', '75%', 0.75, false], ['Two moons, forger', '18%', 0.18, false], ['Two moons, noise', '67%', 0.67, false], ['Spiral, forger', '25%', 0.25, false], ['Spiral, noise', '69%', 0.69, false]],
      decision: 'Noise is steadier. The forger is quicker once it is trained, because it needs a single turn.', tryIt: [['Try the spiral', { shape: 'spiral' }], ['Try two moons', { shape: 'moons' }]] },
  ],
  quiz: [
    q('Spoiling is easy', 'What is left of a photo when noise was added again and again?', 'Only noise', 'In the end nothing of the photo can be seen.', ['A sharper photo', 'Noise hides the photo. It adds nothing to it.'], ['An empty white sheet', 'Noise is not empty. It is full of random dots.'], ['The same photo in black and white', 'The colours are not the only thing that is lost.']),
    q('Guessing the noise', 'What does the network learn to guess?', 'The noise that was mixed in', 'Whoever knows the noise can take it away.', ['The name of what is on the photo', 'That would be a network that recognises things.'], ['Whether a photo is real or a fake', 'That is the task of the detective, in another lesson.'], ['The next photo', 'It looks at one spoiled photo at a time.']),
    q('Guessing the noise', 'Why does nobody have to label the photos?', 'We mixed the noise in ourselves, so the answer is known', 'The task makes its own answers.', ['The photos have their names on the back, and the network reads them', 'No names are needed. The answer is the noise.'], ['A second network writes all the labels', 'There is only one network here.'], ['Labels are forbidden for photos', 'They are allowed. They are just not needed for this task.']),
    q('Starting from nothing', 'What do you give the trained network to get a new picture?', 'Pure noise', 'It takes the noise away turn by turn until a picture stands there.', ['A photo to copy', 'Then the result would not be new.'], ['The rules for drawing', 'Nobody wrote such rules. It learned from examples.'], ['An empty sheet', 'There would be nothing to take away.']),
    q('Many small turns', 'You allow only a single turn. What do you get?', 'A blurry average of everything', 'From pure noise, the first guess cannot be better than that.', ['The sharpest picture, because nothing is lost on the way', 'It is the other way round. Small turns make it sharp.'], ['The very first photo of the training', 'It does not store photos to hand them out.'], ['The same as with ten turns, only faster', 'It is faster, but far worse.']),
    q('Other noise, other picture', 'You start twice from exactly the same noise. What happens?', 'The same picture comes out twice', 'Nothing else is left to chance here.', ['Two very different pictures', 'For that you need different noise.'], ['The second one is always better, since it has practised', 'Making pictures does not change the weights.'], ['Nothing comes out the second time', 'The network can be used as often as you like.']),
    q('Calmer than two rivals', 'What is the price for the calmer training?', 'Making a picture takes many turns', 'The forger needs a single one.', ['It can only make one kind of picture', 'It copies all parts of the data rather well.'], ['Two networks have to be trained at the same time', 'That is so for the forger and the detective.'], ['It needs a label for every photo', 'It needs none.']),
    (r) => { const turns = 10 * between(r, 2, 5), many = between(r, 3, 6); return q('Many small turns', `A model needs ${turns} turns for one picture. You ask for ${many} pictures. How often does the network have to work?`, `${turns * many} times`, `${turns} turns for each of the ${many} pictures.`, [`${turns + many} times`, 'Multiply, because each picture needs all its turns.'], [`${many} times`, 'That would be one turn for each picture.'], [`${turns} times`, 'That is enough for one picture only.']); },
    q('From dots to photos', 'Why do large models squeeze a photo first?', 'Taking noise away from fewer numbers is less work', 'The photo is drawn again at the end.', ['Small photos are always prettier than large ones', 'Beauty is not the reason. The work is.'], ['So that nobody can see the photo while it is being made', 'It is not about hiding anything.'], ['Because noise cannot be mixed into a whole photo', 'It can. There are just very many numbers.']),
  ],
};
