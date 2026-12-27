const { Squeeze } = require('../core/squeeze');
const { between, q } = require('../quiz-tools');

const shade = (v) => `${(v * 100).toFixed(1)}%`;
module.exports = {
  key: 'squeeze', name: 'Squeeze and rebuild', level: 2, kind: 'Autoencoder', test: true,
  about: 'Press a picture into two numbers and rebuild it from them. Then invent pictures nobody ever drew.',
  steps: 600, stepName: 'correction', speed: 3, markEvery: 20,
  create: (settings, seed) => new Squeeze(settings, seed),
  defaults: { digits: 3, code: 2, rate: 0.01 },
  settings: [
    { key: 'code', name: 'Numbers in the middle', short: 'Numbers', values: [1, 2, 4, 8, 16], help: 'How far each picture of 64 pixels is squeezed. With 2, every picture becomes a place on a map.' },
    { key: 'digits', name: 'Digits to learn', short: 'Digits', values: [2, 3, 5, 10], show: (n) => `0 to ${n - 1}`, help: 'More kinds of picture have to share the same few numbers.' },
    { key: 'rate', name: 'Learning rate', values: [0.001, 0.003, 0.01, 0.03], help: 'How far each correction moves the weights.' },
  ],
  measures: [
    { key: 'unseen', name: 'Difference in a rebuilt picture', main: true, better: 'low', format: shade, share: (v) => Math.min(1, v * 4), about: 'How far each pixel is from the original, on average, for 100 pictures it has never seen. Zero would be a perfect copy.' },
    { key: 'training', name: 'The same, on its training pictures', better: 'low', format: shade, share: (v) => Math.min(1, v * 4), about: 'If this is much lower than the one above, it has learned its own pictures by heart.' },
    { key: 'average', name: 'If it always drew the average picture', better: 'low', format: shade, share: (v) => Math.min(1, v * 4), about: 'The simplest rival: one blurry picture for everything. A useful autoencoder must do clearly better.' },
  ],
  status(sim) {
    const e = sim.unseen[sim.shown], { code, picture } = sim.rebuild(e.x), short = [...code].slice(0, 4).map((v) => v.toFixed(2)).join(', ');
    if (!sim.steps) return 'Untrained, so the rebuilt picture on the right is noise.';
    return `A ${e.label} it never saw, squeezed into ${sim.code === 1 ? 'one number' : `${sim.code} numbers`} (${short}${sim.code > 4 ? ', ...' : ''}). Rebuilt, pixels are off by ${shade(sim.miss(e.x, picture))}.`;
  },
  watch: 'Left is a real picture of 64 pixels. In the middle is all that is allowed through: a few numbers. Right is what the second half of the network rebuilds from those numbers alone. Nobody gives it labels. Its only task is to make the right look like the left.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not trained yet', good: true, text: 'Press Train, then come back.' };
    if (now.unseen > now.average * 0.92) return { name: 'No better than a blur', good: false, text: sim.steps < 300 ? 'So far it draws much the same picture for everything. Train for longer.' : 'It draws much the same picture for everything. Allow more numbers in the middle, or fewer kinds of digit.' };
    if (now.unseen - now.training > 0.03) return { name: 'Memorising', good: false, text: 'It rebuilds its own pictures clearly better than new ones. Fewer numbers in the middle would force it to keep only what matters.' };
    if (s.code <= 2) return { name: 'Good for so few numbers', good: true, text: 'The digits are readable but smooth. Two numbers can hold what kind of digit it is and a little of its style. The small quirks of handwriting are lost.' };
    return { name: 'Healthy', good: true, text: 'New pictures come back recognisable. More numbers would keep more detail, at the price of squeezing less.' };
  },
  credit: 'Digit pictures: Optical Recognition of Handwritten Digits (E. Alpaydin, C. Kaynak), UCI Machine Learning Repository, CC BY 4.0.',
  ideas: [
    { term: 'Copying, the hard way', say: 'Here is a strange task. Look at a picture and draw it again. That would be easy, except that everything has to pass through a tiny gap. Only a few numbers fit through.', picture: { kind: 'flow', boxes: ['picture', 'squeeze', 'two numbers', 'rebuild', 'picture'], note: 'everything must fit through the gap' }, see: 'Watch: the original, the gap, and the copy.' },
    { term: 'Its own teacher', say: 'Nobody labels anything. The picture itself is the right answer. Compare the copy with the original, and you know the error of every pixel. Learning like this, from the data alone, is called self supervised.', picture: { kind: 'flow', boxes: ['original', 'copy', 'compare', 'correct'], note: 'the picture is its own answer' }, see: 'Scores: the difference between original and copy.' },
    { term: 'Encoder and decoder', say: 'The first half squeezes and is called the encoder. The second half rebuilds and is called the decoder. They are trained together, as one network, and invent their own secret code.', picture: { kind: 'flow', boxes: ['encoder', 'code', 'decoder'], note: 'two halves, one network' }, see: 'Watch: the code is the bars in the middle.' },
    { term: 'Keeping what matters', say: 'With so little room it cannot store pixels. It has to find what the pictures have in common, such as round or straight, leaning or upright. The gap forces it to understand the pictures a little.', picture: { kind: 'bars', labels: ['64 pixels in', '2 numbers through', '64 pixels out'], from: [1, 1, 1], to: [1, 0.05, 1], note: 'thirty two times smaller' }, see: 'Design: compare 1, 2, 4 and 16 numbers.' },
    { term: 'A map of pictures', say: 'With two numbers, every picture becomes a place on a map. Nobody told the network which digit is which, and yet pictures of the same digit land close together.', picture: { kind: 'dots', movers: [[[0, 0], [-0.6, 0.5], 0], [[0.05, 0], [-0.7, 0.3], 0], [[0, 0.05], [0.6, 0.5], 1], [[0.05, 0.05], [0.7, 0.3], 1], [[-0.05, 0], [0, -0.6], 2], [[0, -0.05], [0.15, -0.5], 2]], note: 'alike pictures move together' }, see: 'Watch: scroll down to the map.' },
    { term: 'Inventing pictures', say: 'Now throw away the first half. Pick any place on the map and let the second half draw it. You get a digit that nobody ever wrote. Programs that make pictures build on this idea.', picture: { kind: 'flow', boxes: ['pick numbers', 'decoder', 'new picture'], note: 'from numbers to a new picture' }, see: 'Test: move the numbers and watch the picture change.' },
    { term: 'What it is good for', say: 'Autoencoders are used to clean up noisy pictures, and to sound an alarm. Something it has never met, like a cracked part in a factory, is rebuilt badly. A bad copy is a warning.', picture: { kind: 'bars', labels: ['usual picture', 'something odd'], from: [0.1, 0.1], to: [0.15, 0.8], note: 'how badly it is rebuilt' }, see: 'Test: rebuild a scribble.' },
  ],
  notes: [
    { question: 'How many numbers should fit through the gap?', text: ['Fewer numbers squeeze harder and lose more. With the digits 0 to 2, the average difference in a pixel of a new picture after 600 corrections, middle of 10 runs. Always drawing the average picture scores 19.3%.'],
      bar: 'difference in a pixel, shorter is better', rows: [['1 number', '14.8%, and in the worst run no better than the average picture', 0.592, false], ['2 numbers', '11.9%', 0.476, true], ['4 numbers', '9.3%', 0.372, false], ['8 numbers', '7.0%', 0.28, false], ['16 numbers', '6.3%', 0.252, false]],
      decision: '2 numbers. The copies are not the sharpest, but two numbers can be drawn as a map, and seeing the map is the point of this lesson. For real use, take the number where more stops helping, here about 8.', tryIt: [['Try 1 number', { code: 1 }], ['Try 8 numbers', { code: 8 }]] },
    { question: 'How many kinds of picture can share two numbers?', text: ['More kinds of digit have to share the same small map, and it gets crowded. Always drawing the average scores 19% to 20%. Middle of 5 to 10 runs:'],
      bar: 'difference in a pixel, shorter is better', rows: [['Digits 0 to 2', '11.9%', 0.476, true], ['Digits 0 to 4', '14.5%', 0.58, false], ['Digits 0 to 9', '16.7%, mostly blurs', 0.668, false], ['Digits 0 to 9 with 8 numbers', '9.2%', 0.368, false]],
      decision: 'Start with three digits. For all ten, open the gap to 8 numbers.', tryIt: [['All ten, 2 numbers', { digits: 10 }], ['All ten, 8 numbers', { digits: 10, code: 8 }]] },
    { question: 'Why these layers and this learning rate?', text: ['The network goes from 64 pixels to 32 units, to the gap, to 32 units and back to 64 pixels. The 32 units on each side let it bend: without them it could only add and subtract fixed patterns.', 'Difference in a pixel after 600 corrections, middle of 10 runs:'],
      bar: 'difference in a pixel, shorter is better', rows: [['0.001', '15.0%', 0.6, false], ['0.003', '12.8%', 0.512, false], ['0.01', '11.9%', 0.476, true], ['0.03', '12.5%, but one run never learned', 0.5, false]],
      decision: '0.01. It learns the most in the time given, and every run succeeded.', tryIt: [['Try 0.001', { rate: 0.001 }]] },
  ],
  quiz: [
    q('Its own teacher', 'An autoencoder has no labels. What is its right answer?', 'Its own input', 'The copy is compared with the original, pixel by pixel.', ['The name of the digit', 'Nobody tells it which digit it is.'], ['There is none, so it cannot learn', 'The input serves as the answer, and that is enough to learn from.'], ['A blank picture', 'It must rebuild what went in, not something empty.']),
    q('Encoder and decoder', 'What does the decoder get to see?', 'Only the few numbers in the middle', 'That is why those numbers must hold everything that matters.', ['The original picture', 'Then copying would be trivial and nothing would be learned.'], ['The label of the picture', 'There are no labels in this lesson.'], ['Half of the picture', 'It gets no pixels at all. Only the numbers in the middle.']),
    q('Keeping what matters', 'Why make the middle so small?', 'So that it has to find what the pictures have in common', 'With plenty of room it could simply pass the pixels through.', ['So that it trains without any errors', 'A small middle makes the copies worse, not perfect.'], ['Because phones cannot store more', '64 numbers would be no problem. The gap is there on purpose.'], ['So that it trains faster', 'Speed is not the aim. The squeeze forces it to find what matters.']),
    (r) => { const side = [8, 10, 16, 20][between(r, 0, 3)], code = [2, 4, 5][between(r, 0, 2)], n = side * side; return q('Copying, the hard way', `A picture of ${side} by ${side} pixels is squeezed into ${code} numbers. How many times smaller is that?`, `${+(n / code).toFixed(1)} times`, `${side} times ${side} is ${n} pixels, and ${n} divided by ${code} is ${+(n / code).toFixed(1)}.`, [`${n * code} times`, 'That multiplies. How many times smaller is a division.'], [`${n - code} times`, 'That subtracts. How many times smaller is a division.'], [`${code} times`, 'That is how many numbers are left, not how much smaller it is.']); },
    q('A map of pictures', 'Pictures of the same digit land close together on the map. Who told the network to do that?', 'Nobody. Alike pictures need alike numbers to be rebuilt', 'The grouping comes out of the copying task by itself.', ['The labels of the digits', 'It never sees them. The colours on the map are only for you.'], ['The learning rate', 'That only sets how far each correction goes.'], ['A person who sorted the pictures', 'Nobody sorted them. It follows from having to rebuild them.']),
    q('Inventing pictures', 'How do you get a picture that nobody ever drew?', 'Choose numbers yourself and let the decoder draw them', 'The first half is not needed for that.', ['Show it a new picture', 'Then it copies that picture.'], ['Train it for longer', 'That improves the copies. Inventing needs numbers of your own.'], ['Mix two pictures by hand', 'No drawing is needed. New numbers in the middle are enough.']),
    q('What it is good for', 'An autoencoder trained on good machine parts rebuilds one part very badly. What does that suggest?', 'The part looks different from the ones it learned', 'Unusual things do not fit its code, so they come back wrong. It is worth a look.', ['The part is certainly perfect', 'A perfect part would look like those it learned, and be rebuilt well.'], ['The network has forgotten everything', 'Then every part would be rebuilt badly.'], ['The part is too small to see', 'Size is not the question. It differs from what was learned.']),
    q('Copying, the hard way', 'With 16 numbers the copies are sharper than with 2. What did you give up?', 'You squeeze less, and lose the simple map', 'Two numbers can be drawn as a map. Sixteen cannot.', ['Nothing at all', 'There is always a price: here, less squeezing.'], ['The ability to learn', 'It learns well with 16 numbers.'], ['The pictures themselves', 'The pictures stay. What you lose is the tight squeeze.']),
  ],
};
