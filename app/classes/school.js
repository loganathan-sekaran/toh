// One lesson for each class of its own: the maths that is learned in that class, and where a
// learning machine uses it. `sums` are questions with fresh numbers each time. One of them also
// goes into every other quiz of the class, so the numbers in a quiz fit the learner.
const { between, pick, q } = require('../quiz-tools');
const { show, row, flow, bars, idea } = require('./easy');

const stars = (n, sign = '⭐') => sign.repeat(n);
// A sum with one right answer and the wrong ones that are not the same as it or as each other.
// A wrong number near the right one, written in the same way ("+3", "40%", "0.5", "4 times"), for a sum
// that lists fewer than three wrong answers of its own. Null when the answer is not a plain number.
const nearby = (right, taken) => {
  const m = /^([+-]?)(\d+)(?:\.(\d+))?(\D*)$/.exec(right);
  if (!m) return null;
  const places = (m[3] || '').length, unit = 10 ** places, value = Math.round(Number(`${m[1] === '-' ? '-' : ''}${m[2]}.${m[3] || 0}`) * unit);
  const write = (n) => `${n < 0 ? '-' : m[1] === '+' && n > 0 ? '+' : ''}${(Math.abs(n) / unit).toFixed(places)}${m[4]}`;
  for (const by of [2, 3, -2, 4, -3, 5, 1, -1]) {
    const n = value + by, text = write(n);
    if ((value < 0 || n >= 0) && !(m[4] === '%' && n > 100 * unit) && !taken.has(text)) return text;
  }
  return null;
};
const sum = (term, ask, right, why, wrong) => {
  const seen = new Set([String(right)]), rest = [];
  for (const [value, reason] of wrong) if (!seen.has(String(value))) { seen.add(String(value)); rest.push([String(value), reason]); }
  while (rest.length < 3) { const more = nearby(String(right), seen); if (more === null) break; seen.add(more); rest.push([more, 'Close, but work it out once more.']); }
  return q(term, ask, String(right), why, ...rest.slice(0, 3));
};
const NEAR = 'Close, but count once more.', FAR = 'That is too far away. Try once more.';

const SCHOOL = {
  kg: {
    name: 'Count with Pico', about: 'One, two, three stars!',
    ideas: [
      idea('Counting stars', 'Pico gives the machine a star when it is right. One star, two stars, three stars!', row(['⭐', '⭐', '⭐'], 'one, two, three')),
      idea('Same or not', 'Two cats are the same. A cat and a car are not. The machine looks for things that are the same.', row(['🐱', '🐱', '🚗'], 'which one is different?')),
      idea('More and less', 'Here are many stars. Here is one star. More stars means the machine did well!', row(['⭐', '⭐⭐⭐'], 'a little, a lot')),
    ],
    sums: [
      (r) => { const n = between(r, 1, 5); return sum('Counting stars', `How many stars? ${stars(n)}`, n, `Yes! We count to ${n}.`, [[n + 1, NEAR], [n > 1 ? n - 1 : 3, NEAR], [n + 2, FAR]]); },
      (r) => { const n = between(r, 1, 4); return sum('More and less', `Pico has ${stars(n)}. One more star comes. How many now?`, n + 1, `Yes! After ${n} comes ${n + 1}.`, [[n, 'One more star came. Count it too.'], [n + 2, 'That is one too many.']]); },
    ],
    quiz: [
      q('Same or not', 'Which one is the same as 🐱?', '🐱', 'Yes! Two cats.', ['🚗', 'That is a car, not a cat.'], ['🍎', 'That is an apple, not a cat.'], ['🐶', 'That is a dog, not a cat.']),
      q('More and less', 'Where are more stars?', '⭐⭐⭐', 'Yes! Three is more than one.', ['⭐', 'That is only one star.'], ['⭐⭐', 'Two is a little less than three.'], ['No stars', 'No stars is the fewest of all.']),
    ],
  },
  1: {
    name: 'Adding stars', about: 'Plus and minus with a robot.',
    ideas: [
      idea('Plus for right', 'The machine got four right. Then it got two more right. Four plus two makes six!', row(['⭐⭐⭐⭐', '➕', '⭐⭐'], 'four plus two')),
      idea('Minus for wrong', 'There were ten pictures. The machine got three wrong. Ten take away three is seven right.', row(['🔟', '➖', '3️⃣'], 'ten take away three')),
      idea('Watch the number grow', 'On day one it had two right. On day two it had five. On day three it had nine. It is learning!', bars(['day 1', 'day 2', 'day 3'], [0, 0, 0], [0.2, 0.5, 0.9], 'more every day')),
    ],
    sums: [
      (r) => { const a = between(r, 1, 6), b = between(r, 1, 4); return sum('Plus for right', `The machine got ${a} right, then ${b} more. How many is that?`, a + b, `${a} plus ${b} is ${a + b}.`, [[a + b + 1, NEAR], [a + b - 1, NEAR]]); },
      (r) => { const n = between(r, 6, 10), w = between(r, 1, 4); return sum('Minus for wrong', `There are ${n} pictures. ${w} are wrong. How many are right?`, n - w, `${n} take away ${w} is ${n - w}.`, [[n - w + 1, NEAR], [n, 'Take away the wrong ones first.'], [n + w, 'That is plus. We need minus.']]); },
    ],
    quiz: [
      q('Watch the number grow', 'Day one: 3 right. Day two: 7 right. What happened?', '😀 It got better', 'Yes! 7 is more than 3.', ['😢 It got worse', '7 is more than 3, not less.'], ['😐 Nothing changed', '3 and 7 are not the same.'], ['🙈 It forgot it all', '7 right is not forgetting. It is more than 3.']),
      q('Plus for right', 'Which one is the biggest?', '9', 'Yes! 9 is the biggest here.', ['6', '6 is smaller than 9.'], ['2', '2 is the smallest here.'], ['7', '7 is big, but 9 is bigger.']),
    ],
  },
  2: {
    name: 'Tens and ones', about: 'Big numbers for a clever machine.',
    ideas: [
      idea('Tens and ones', 'The machine looked at thirty four pictures. That is three tens and four ones.', row(['🔟🔟🔟', '1️⃣1️⃣1️⃣1️⃣'], 'thirty four')),
      idea('Which is more?', 'Machine one got forty two right. Machine two got twenty eight right. Four tens are more than two tens. Machine one wins!', bars(['machine one: 42', 'machine two: 28'], [0, 0], [0.84, 0.56], 'compare the tens first')),
      idea('Find the pattern', 'Two, four, six, eight. What comes next? The machine is good at finding patterns. You are too!', row(['2️⃣', '4️⃣', '6️⃣', '8️⃣', '❓'], 'always two more')),
    ],
    sums: [
      (r) => { const n = between(r, 3, 9) * 10, w = between(r, 1, 9); return sum('Tens and ones', `The machine saw ${n} pictures and got ${w} wrong. How many were right?`, n - w, `${n} take away ${w} is ${n - w}.`, [[n + w, 'That is plus. Take away instead.'], [n - w + 10, 'Look at the tens again.'], [n - w - 10, 'Look at the tens again.']]); },
      (r) => { const by = pick(r, [2, 5, 10]), a = by * between(r, 1, 4); return sum('Find the pattern', `${a}, ${a + by}, ${a + 2 * by}. What comes next?`, a + 3 * by, `It is always ${by} more.`, [[a + 2 * by + 1, `It does not grow by 1. It grows by ${by}.`], [a + 4 * by, 'That comes one later.']]); },
    ],
    quiz: [
      q('Which is more?', 'Which machine is better?', 'The one with 51 right', '5 tens are more than 4 tens and 1 ten.', ['The one with 49 right', '49 has only 4 tens.'], ['The one with 15 right', '15 has only 1 ten.'], ['The one with 50 right', '50 is close, but 51 is one more.']),
      q('Tens and ones', 'What is 6 tens and 2 ones?', '62', 'Sixty and two make sixty two.', ['26', 'That is 2 tens and 6 ones.'], ['8', 'That is 6 plus 2. But six are tens!'], ['602', 'That would be six hundreds and two ones.']),
    ],
  },
  3: {
    name: 'Times tables at work', about: 'How a picture is counted.',
    ideas: [
      idea('Rows and columns', 'A picture for a machine is made of little squares in rows. Six rows with four squares each make six times four, and that is twenty four squares.', show('digits', 'rows of little squares')),
      idea('Bigger pictures', 'Eight rows of eight make sixty four squares. The machine reads all sixty four, one number for each.', { kind: 'grid', mode: 'pixels', note: '8 times 8 squares' }),
      idea('Sharing out', 'Twenty four pictures go to four machines. Each one gets the same number. Twenty four shared by four is six. Many machines together learn faster.', row(['🤖', '🤖', '🤖', '🤖'], '24 shared by 4')),
      idea('Again and again', 'If the machine practises ten times a minute, it practises fifty times in five minutes. That is why computers learn so quickly.', bars(['1 minute', '3 minutes', '5 minutes'], [0, 0, 0], [0.2, 0.6, 1], 'ten more each minute')),
    ],
    sums: [
      (r) => { const a = between(r, 3, 9), b = between(r, 3, 9); return sum('Rows and columns', `A picture has ${a} rows with ${b} squares each. How many squares is that?`, a * b, `${a} times ${b} is ${a * b}.`, [[a + b, 'That is plus. Rows and columns are multiplied.'], [a * b + b, 'That is one row too many.'], [a * b - b, 'That is one row too few.']]); },
      (r) => { const a = between(r, 2, 6), b = between(r, 3, 9); return sum('Sharing out', `${a * b} pictures are shared by ${a} machines. How many does each one get?`, b, `${a} times ${b} is ${a * b}, so each one gets ${b}.`, [[b + 1, `${a} times ${b + 1} would be ${a * (b + 1)}. That is too many.`], [b - 1, `${a} times ${b - 1} is only ${a * (b - 1)}.`]]); },
      (r) => { const a = between(r, 4, 9), t = between(r, 3, 6) * 10; return sum('Again and again', `It practises ${t} times a minute. How often is that in ${a} minutes?`, a * t, `${a} times ${t} is ${a * t}.`, [[a + t, 'Plus is not enough. It practises again every minute.'], [a * t + t, 'That is one minute too many.'], [a * t - t, 'That is one minute too few.']]); },
    ],
    quiz: [
      q('Bigger pictures', 'Which picture has the most squares?', '9 rows of 9', '9 times 9 is 81.', ['8 rows of 10', '8 times 10 is 80. That is one less than 81.'], ['7 rows of 7', '7 times 7 is only 49.'], ['6 rows of 12', '6 times 12 is 72. 9 times 9 is 81.']),
      q('Sharing out', 'Why do many machines work together?', 'The work is done faster', 'Each one gets only a part of it.', ['They are lonely', 'Machines do not feel lonely.'], ['The numbers get prettier', 'The numbers stay the same.'], ['Each one works more slowly', 'Each works as before. Together they finish sooner.']),
    ],
  },
  4: {
    name: 'Parts of a whole', about: 'Fractions show how good it is.',
    ideas: [
      idea('Part right, part wrong', 'The machine looks at eight pictures and gets six right. We write six eighths. That is the same as three quarters.', { kind: 'cards', count: 8, note: '6 of 8 are right' }),
      idea('Comparing parts', 'One machine gets one half right. Another gets three quarters right. Three quarters is more than one half, so the second one is better.', bars(['one half', 'three quarters'], [0, 0], [0.5, 0.75], 'three quarters is more')),
      idea('Learn with some, test with some', 'Take all your pictures. Three quarters are for learning. One quarter is hidden for the test. Together that is one whole.', flow(['learn', 'learn', 'learn', 'test'], 'four quarters')),
      idea('Big numbers', 'Real machines learn from thousands and thousands of pictures. To write such numbers we need many places, thousands, hundreds, tens and ones.', row(['1️⃣', '0️⃣', '0️⃣', '0️⃣', '0️⃣'], 'ten thousand')),
    ],
    sums: [
      (r) => { const d = pick(r, [2, 3, 4, 5]), k = between(r, 1, d - 1), n = d * between(r, 3, 9); return sum('Part right, part wrong', `The machine saw ${n} pictures. ${k}/${d} of them were right. How many is that?`, n / d * k, `${n} divided by ${d} is ${n / d}${k > 1 ? `, times ${k} is ${n / d * k}` : ''}.`, [[n - n / d * k, 'Those are the wrong ones.'], [n / d * k + 2, NEAR], [n / d * k + 1, NEAR]]); },
      (r) => { const [a, b] = pick(r, [['3/4', '1/2'], ['2/3', '1/3'], ['4/5', '1/2'], ['5/6', '2/3'], ['7/8', '3/4']]); return q('Comparing parts', `Which machine is better, the one with ${a} right or the one with ${b} right?`, `The one with ${a}`, `${a} is more than ${b}.`, [`The one with ${b}`, `${b} is less than ${a}. Draw a bar to see it.`], ['They are equal', 'Draw two bars of the same length and compare.'], ['You cannot tell', 'You can. Compare the two numbers.']); },
      (r) => { const n = 4 * between(r, 5, 25); return sum('Learn with some, test with some', `You have ${n} pictures. A quarter is hidden for the test. How many are for the test?`, n / 4, `${n} divided by 4 is ${n / 4}.`, [[n / 2, 'That is a half.'], [3 * n / 4, 'Those are for learning.']]); },
    ],
    quiz: [
      q('Big numbers', 'What is ten thousand and five in digits?', '10,005', 'One ten thousand and five ones.', ['1,005', 'That is one thousand and five.'], ['100,005', 'That is a hundred thousand and five.'], ['10,050', 'That is ten thousand and fifty.']),
      q('Part right, part wrong', '6/8 is the same as which fraction?', '3/4', 'Divide top and bottom by 2.', ['1/2', 'Half of 8 is 4, not 6.'], ['6/4', 'That is more than one whole.'], ['4/3', 'That is more than one whole. 6/8 is less than one.']),
    ],
  },
  5: {
    name: 'Decimals in a picture', about: 'From white to black in small steps.',
    ideas: [
      idea('Between nought and one', 'White paper is nought. Black ink is one. Grey lies in between. A light grey is nought point two, and a dark grey is nought point eight.', bars(['light grey: 0.2', 'grey: 0.5', 'dark grey: 0.8'], [0, 0, 0], [0.2, 0.5, 0.8], 'how much ink')),
      idea('Adding decimals', 'The machine gives points to words. Nice gets nought point six, and sunny gets nought point three. Together that is nought point nine. Quite happy!', { kind: 'words', words: ['nice', 'and', 'sunny'], weights: [0.6, 0, 0.3], note: '0.6 and 0.3' }),
      idea('Tiny steps', 'When the machine learns, it changes its numbers by tiny steps, maybe nought point nought one at a time. A hundred such steps make one whole.', row(['🐜', '👣', '👣', '👣'], 'tiny steps add up')),
      idea('Area', 'A picture that is twenty squares wide and thirty squares high has six hundred squares. Make it twice as wide and twice as high, and it has four times as many.', bars(['20 by 30', '40 by 60'], [0, 0], [0.25, 1], 'four times as many')),
    ],
    sums: [
      (r) => { const a = between(r, 1, 6), b = between(r, 1, 9 - a); return sum('Adding decimals', `One word gets 0.${a} points and another 0.${b}. How many points is that together?`, ((a + b) / 10).toFixed(1), `${a} tenths and ${b} tenths are ${a + b} tenths.`, [[`0.0${a + b}`, 'Those are hundredths. We added tenths.'], [String(a + b), 'That is far more than one. Mind the point.']]); },
      (r) => { const w = between(r, 2, 6) * 10, h = between(r, 2, 6) * 10; return sum('Area', `A picture is ${w} squares wide and ${h} squares high. How many squares does it have?`, w * h, `${w} times ${h} is ${w * h}.`, [[2 * (w + h), 'That is the way around it, the perimeter.'], [w + h, 'Multiply, do not add.'], [w * h / 10, 'One nought is missing.']]); },
      (r) => { const n = between(r, 2, 9); return sum('Tiny steps', `Each step is 0.01. How far do ${n * 10} steps go?`, `0.${n}`, `${n * 10} hundredths are ${n} tenths.`, [[`0.0${n}`, `That is only ${n} steps.`], [String(n), `That would take ${n * 100} steps.`]]); },
    ],
    quiz: [
      q('Between nought and one', 'Which grey is the darkest?', '0.75', '75 hundredths is more than 70 hundredths and more than 9 hundredths.', ['0.7', '0.7 is 70 hundredths, a bit less than 75.'], ['0.09', 'That is only 9 hundredths, nearly white.'], ['0.5', '0.5 is in the middle. 0.75 is darker.']),
      q('Area', 'A picture gets twice as wide and twice as high. How many squares does it have now?', '4 times as many', '2 times 2 is 4.', ['2 times as many', 'It got wider and also higher.'], ['The same number', 'A bigger picture has more squares.'], ['8 times as many', 'Twice in two directions is 2 times 2, which is 4.']),
    ],
  },
  6: {
    name: 'Plus, minus and ratio', about: 'Weights can push for or against.',
    ideas: [
      idea('Numbers below zero', 'A weight in a network can be negative. A positive weight speaks for an answer, a negative weight speaks against it. Add them up, and the sign of the sum decides.', bars(['great: plus 5', 'boring: minus 3', 'sum: plus 2'], [0.5, 0.5, 0.5], [1, 0.2, 0.7], 'for and against')),
      idea('Ratio', 'If a machine gets three right for every one it gets wrong, the ratio is three to one. Out of forty answers, thirty are right and ten are wrong.', { kind: 'cards', count: 4, note: 'three right, one wrong' }),
      idea('Letters for numbers', 'We do not know the weight yet, so we call it w. If five times w should be thirty, then w must be six. A machine finds its weights by trying and correcting.', flow(['5', 'times w', 'is 30', 'w is 6'], 'which number fits?')),
      idea('Reading a chart', 'A chart shows at a glance how the learning goes. If the bars of the error get shorter, all is well. If they stay the same, something is wrong.', bars(['error, day 1', 'error, day 2', 'error, day 3'], [1, 1, 1], [0.9, 0.5, 0.2], 'shorter is better')),
    ],
    sums: [
      (r) => { const a = between(r, 2, 9), c = between(r, 2, 8), b = c >= a ? c + 1 : c, s = a - b; return sum('Numbers below zero', `One weight is +${a}, the other is -${b}. What is their sum?`, s > 0 ? `+${s}` : s, `${a} take away ${b} is ${s}.`, [[a + b, 'That adds both. One of them is negative.'], [s > 0 ? -s : `+${-s}`, 'The size is right, but not the sign.'], [`-${a + b}`, 'Only one of them is negative.']]); },
      (r) => { const a = between(r, 2, 5), t = between(r, 3, 9); return sum('Ratio', `Right and wrong answers are in the ratio ${a} to 1. There are ${(a + 1) * t} answers. How many are right?`, a * t, `${a + 1} parts in all, so one part is ${t}, and ${a} parts are ${a * t}.`, [[t, 'Those are the wrong ones.'], [a * t + t, 'That is all of them.']]); },
      (r) => { const w = between(r, 3, 9), k = between(r, 2, 9); return sum('Letters for numbers', `${k} times w is ${k * w}. What is w?`, w, `${k * w} divided by ${k} is ${w}.`, [[k * w - k, `That takes away ${k}. Divide instead.`], [w + 1, `${k} times ${w + 1} would be ${k * (w + 1)}.`]]); },
    ],
    quiz: [
      q('Reading a chart', 'The error bars are: 9, 5, 3, 2. What do you conclude?', 'It is learning', 'The error gets smaller and smaller.', ['It is getting worse', 'A shorter error bar is better.'], ['It has stopped learning', 'The bars still get shorter each time.'], ['It learns faster every time', 'The steps get smaller: 4, then 2, then 1. It is learning, but more slowly.']),
      q('Numbers below zero', 'The sum of all weights for "happy" is -4. What does the machine say?', 'Not happy', 'The words against it weigh more.', ['Very happy', 'Then the sum would be well above zero.'], ['It cannot decide', 'That would be a sum of 0.'], ['A little happy', 'Below zero means not happy, and -4 is well below.']),
      q('Letters for numbers', 'Why do we write w and not a number?', 'We do not know the number yet', 'The machine has to find it.', ['Because w looks nice', 'Any letter would do.'], ['Because numbers are not allowed', 'In the end, w is a number.'], ['Because it is always 1', 'It is not fixed. Training finds its value.']),
    ],
  },
  7: {
    name: 'Percent and average', about: 'How we say how good a model is.',
    ideas: [
      idea('Accuracy in percent', 'Forty five right out of fifty is ninety out of a hundred, or ninety percent. With percent you can compare models that took tests of different sizes.', bars(['45 of 50', '80 of 100'], [0, 0], [0.9, 0.8], 'percent makes them comparable')),
      idea('The average error', 'Add up all the errors and divide by how many there are. That is the mean. One number now tells you how far off the model usually is.', flow(['errors', 'add up', 'divide', 'mean'], 'one number for all')),
      idea('Simple equations', 'A neuron multiplies and adds. If three times w plus two makes fourteen, then three times w is twelve and w is four. Training solves such puzzles with thousands of unknowns.', flow(['3 w + 2', 'is 14', '3 w is 12', 'w is 4'], 'step by step')),
      idea('Do not trust the average alone', 'Errors of one, one, one and nine have a mean of three. Yet three of the four are small and one is huge. Always look at the single values too.', bars(['error 1', 'error 2', 'error 3', 'error 4'], [0, 0, 0, 0], [0.11, 0.11, 0.11, 1], 'one is quite different')),
    ],
    sums: [
      (r) => { const n = pick(r, [20, 25, 50]), k = between(r, Math.ceil(n * 0.6), n - 1), p = 100 * k / n; return sum('Accuracy in percent', `A model gets ${k} of ${n} right. What is its accuracy?`, `${p}%`, `${k} times ${100 / n} is ${p}, so ${p} of 100.`, [[`${k}%`, `That would be ${k} of 100. The test had only ${n}.`], [`${100 - p}%`, 'That is the share it got wrong.'], [`${p + 5}%`, `That would be ${(p + 5) * n / 100} right answers.`]]); },
      (r) => { const m = between(r, 3, 8), a = between(r, 1, m - 1), b = between(r, 0, 2); return sum('The average error', `The errors are ${m - a}, ${m + a - b} and ${m + b}. What is the mean?`, m, `Their sum is ${3 * m}, divided by 3 is ${m}.`, [[3 * m, 'That is the sum. Divide it by 3.'], [m + 1, 'Add once more.'], [m + a - b, 'That is only the one in the middle.']]); },
      (r) => { const w = between(r, 2, 9), k = between(r, 2, 6), b = between(r, 1, 9); return sum('Simple equations', `${k}w + ${b} = ${k * w + b}. What is w?`, w, `Take away ${b}, then divide ${k * w} by ${k}.`, [[k * w, `Nearly. Now divide by ${k}.`], [w + 1, `Put it in: ${k} times ${w + 1} plus ${b} is ${k * (w + 1) + b}.`]]); },
    ],
    quiz: [
      q('Accuracy in percent', 'Model A got 18 of 20 right, model B got 85 of 100. Which is better?', 'Model A', '18 of 20 is 90%, and B has 85%.', ['Model B, 85 is more than 18', 'The tests had different sizes. Compare percent.'], ['They are equal', '90% and 85% are not equal.'], ['Model B, it answered more questions', 'More questions do not make it better. Compare the shares: 90% and 85%.']),
      q('Do not trust the average alone', 'The mean error is small. What should you still look at?', 'The largest single errors', 'A few huge errors can hide behind a small mean.', ['The colour of the chart', 'That says nothing about the errors.'], ['Nothing, the mean says it all', 'The mean hides how the errors are spread.'], ['Only the smallest errors', 'Small errors do no harm. The large ones can.']),
      q('Accuracy in percent', 'Accuracy goes from 50% to 75%. How many more of 200 answers are right?', '50', '75% of 200 is 150, and 50% is 100.', ['25', 'That would be 25 of 100. There are 200.'], ['75', 'Compare 150 with 100.'], ['150', '150 is how many are right at 75%. The question asks how many more.']),
    ],
  },
  8: {
    name: 'The equation of a neuron', about: 'y = w x + b, and it learns.',
    ideas: [
      idea('A neuron is an equation', 'You know linear equations with one variable. A neuron is just that. The output y is w times x plus b. The input is x, and the neuron has to find w and b.', flow(['x', 'times w', 'plus b', 'y'], 'one neuron')),
      idea('Its graph is a straight line', 'Draw all the outputs of a neuron and you get a straight line. The weight w says how steep it is. The number b says where it crosses the upright axis.', { kind: 'dots', dots: [[-0.7, -0.5], [-0.3, -0.15], [0.1, 0.1], [0.5, 0.4], [0.8, 0.7]], line: [[-0.2, -0.6], [0.8, 0.05]], note: 'w tilts, b lifts' }),
      idea('Squares punish big mistakes', 'We square each error before adding. An error of two becomes four, and an error of ten becomes a hundred. So a model that learns this way fears big errors most.', bars(['error 2, squared', 'error 5, squared', 'error 10, squared'], [0, 0, 0], [0.04, 0.25, 1], 'big errors weigh far more')),
      idea('Powers and huge numbers', 'Large language models have billions of weights. One billion is ten to the power of nine. With powers we can write and compare such numbers.', bars(['thousand', 'million', 'billion'], [0, 0, 0], [0.33, 0.67, 1], 'three more noughts each time')),
    ],
    sums: [
      (r) => { const w = between(r, 2, 7), b = between(r, -5, 6) || 1, x = between(r, 2, 9), y = w * x + b; return sum('A neuron is an equation', `y = ${w}x ${b < 0 ? '-' : '+'} ${Math.abs(b)}. What is y for x = ${x}?`, y, `${w} times ${x} is ${w * x}, ${b < 0 ? 'minus' : 'plus'} ${Math.abs(b)} is ${y}.`, [[w * (x + b), 'That adds before multiplying. Multiply first.'], [w * x - b, 'The sign of b got lost.'], [w + x + b, 'The weight multiplies x.']]); },
      (r) => { const w = between(r, 2, 6), b = between(r, 1, 5), x = between(r, 2, 5); return sum('Its graph is a straight line', `A line goes through (0, ${b}) and (${x}, ${b + w * x}). What is w?`, w, `y grows by ${w * x} while x grows by ${x}, so by ${w} for each step.`, [[b, 'That is b, where the line crosses the upright axis.'], [w * x, `That is the whole rise. Divide it by ${x}.`], [w + 1, 'Divide the rise by the run once more.']]); },
      (r) => { const a = between(r, 2, 6), k = between(r, 2, 4); return sum('Squares punish big mistakes', `One error is ${a}, another is ${k} times as big. How many times as big is its square?`, `${k * k} times`, `${k * a} squared is ${k * k * a * a}, and ${a} squared is ${a * a}.`, [[`${k} times`, 'That is true for the errors, not for their squares.'], [`${2 * k + 1} times`, 'Square the factor, do not double it.']]); },
    ],
    quiz: [
      q('Its graph is a straight line', 'The neuron makes w larger. What happens to the line?', 'It gets steeper', 'w is the slope.', ['It moves up', 'That is what a larger b does.'], ['It bends', 'A single neuron always draws a straight line.'], ['It gets flatter', 'A smaller w makes it flatter. A larger w makes it steeper.']),
      q('Powers and huge numbers', 'A model has 7 × 10⁹ weights. How many is that?', '7 billion', '10⁹ is a one with nine noughts.', ['7 million', 'A million is 10⁶.'], ['63', 'That multiplies by 9. The 9 counts the noughts.'], ['70 billion', 'That would be 7 × 10¹⁰.']),
      q('Squares punish big mistakes', 'Model A has errors 5 and 5, model B has 1 and 9. Which has the smaller sum of squares?', 'Model A', 'A has 25 + 25 = 50. B has 1 + 81 = 82.', ['Model B', 'Its error of 9 alone brings 81.'], ['They are equal', 'The errors add up to 10 in both, but the squares do not.'], ['It depends on the order', 'The order of adding does not change a sum.']),
    ],
  },
  9: {
    name: 'Coordinates and borders', about: 'Which side of the line?',
    ideas: [
      idea('Every example is a point', 'Give each example two numbers, say the length and the width of a leaf. Then it is a point with two coordinates. With more numbers it is a point in a space of more dimensions.', show('flowers', 'each flower is a point')),
      idea('A line as a border', 'The equation a x plus b y plus c equals nought is a line. Put a point into the left side. If the result is positive, it lies on one side, if negative, on the other. A single neuron decides exactly like this.', { kind: 'dots', dots: [[-0.6, 0.5, 0], [-0.4, 0.7, 0], [-0.7, 0, 0], [0.5, -0.4, 1], [0.7, 0.1, 1], [0.3, -0.7, 1]], line: [[0.1, 0.4], [1.1, 0.1]], note: 'positive here, negative there' }),
      idea('Distance means similarity', 'By the theorem of Pythagoras you get the distance between two points from their coordinates. Close points are similar examples. The nearest neighbour method uses nothing else.', show('clusters', 'near means alike')),
      idea('Chances from experiments', 'Toss a coin a hundred times and count. The share of heads is the experimental probability. We measure a model in the same way, by counting how often it is right.', bars(['after 10 tosses', 'after 100', 'after 1000'], [0, 0, 0], [0.7, 0.54, 0.5], 'it settles with more tries')),
    ],
    sums: [
      (r) => { const x = between(r, 1, 5), d = pick(r, [-2, -1, 1, 2]), m = between(r, 2, 3), c = between(r, 1, 4), y = m * x + c + d; return q('A line as a border', `The border is y = ${m}x + ${c}. Where does the point (${x}, ${y}) lie?`, d > 0 ? 'Above the line' : 'Below the line', `At x = ${x} the line is at ${m * x + c}, and the point is at ${y}.`, [d > 0 ? 'Below the line' : 'Above the line', `Put x = ${x} into the equation and compare.`], ['On the line', `Then y would have to be ${m * x + c}.`], ['It cannot be worked out', 'It can. Put x into the line and compare with y.']); },
      (r) => { const [a, b, h] = pick(r, [[3, 4, 5], [6, 8, 10], [5, 12, 13], [8, 15, 17]]), x = between(r, 0, 4), y = between(r, 0, 4); return sum('Distance means similarity', `How far apart are (${x}, ${y}) and (${x + a}, ${y + b})?`, h, `${a}² + ${b}² = ${h * h}, and the root of that is ${h}.`, [[a + b, 'That is the way around the corner.'], [h * h, 'Now take the square root.']]); },
      (r) => { const n = pick(r, [50, 200, 400]), k = n * pick(r, [0.6, 0.7, 0.9, 0.95]); return sum('Chances from experiments', `A model is right in ${Math.round(k)} of ${n} trials. What is the experimental probability that it is right?`, k / n, `${Math.round(k)} divided by ${n}.`, [[Number((1 - k / n).toFixed(2)), 'That is the probability that it is wrong.'], [Number((k / n / 2).toFixed(3)), 'Divide by the number of trials.']]); },
    ],
    quiz: [
      q('Every example is a point', 'Each flower has four measurements. In what kind of space is it a point?', 'One with four dimensions', 'One coordinate for each measurement.', ['One with two dimensions', 'That holds only two measurements.'], ['It is not a point', 'Four numbers are the four coordinates of a point.'], ['One with one dimension', 'One number would need one dimension. Here there are four.']),
      q('A line as a border', 'Two points give results of opposite sign when put into a x + b y + c. What follows?', 'They lie on different sides of the line', 'The sign tells the side.', ['They are the same point', 'The same point gives the same result.'], ['Both lie on the line', 'Then both results would be 0.'], ['They lie on the same side, at different distances', 'The same sign would mean the same side.']),
      q('Distance means similarity', 'One feature is measured in millimetres and one in metres. What goes wrong with distances?', 'The one with big numbers decides nearly everything', 'That is why features are first brought to the same scale.', ['Nothing', 'The size of the numbers goes into the distance.'], ['The distances become negative', 'A distance is never negative.'], ['The one with small numbers decides nearly everything', 'It is the other way round. Big numbers swamp small ones.']),
    ],
  },
  10: {
    name: 'Probability and statistics', about: 'Why a model speaks in chances.',
    ideas: [
      idea('Scores become chances', 'A classifier gives each answer a probability between nought and one, and together they make one. So if spam gets nought point eight, not spam gets nought point two.', bars(['spam', 'not spam'], [0.5, 0.5], [0.8, 0.2], 'together they make one')),
      idea('Mean, median and outliers', 'One absurd value pulls the mean far away, but hardly moves the median. If your data has such outliers, a model trained on squared errors is pulled away too.', bars(['median', 'mean with an outlier'], [0.3, 0.3], [0.3, 0.8], 'one value pulls the mean')),
      idea('Quadratics have a lowest point', 'Plot the squared error against one weight. The curve is a parabola, open at the top. Training means rolling down to its lowest point.', { kind: 'dots', dots: [[-0.9, 0.8], [-0.6, 0.15], [-0.3, -0.25], [0, -0.4], [0.3, -0.25], [0.6, 0.15], [0.9, 0.8]], movers: [[[-0.9, 0.8], [0, -0.4], 1]], note: 'the lowest point is the best weight' }),
      idea('Accuracy can deceive', 'If one letter in a hundred is spam, a model that always says not spam is right ninety nine times in a hundred, and useless. So also ask how many of the spam letters it finds.', bars(['accuracy', 'spam found'], [0, 0], [0.99, 0.02], 'right, and useless')),
    ],
    sums: [
      (r) => { const a = between(r, 4, 7), b = between(r, 1, 9 - a); return sum('Scores become chances', `Three answers are possible. Two have the chances 0.${a} and 0.${b}. What is left for the third?`, `0.${10 - a - b}`, 'All three together make 1.', [[`0.${a + b}`, 'That is the sum of the first two.'], [`1.${a}`, 'A probability is never above 1.'], ['0', 'The first two do not reach 1 yet.']]); },
      (r) => { const t = between(r, 2, 6), k = between(r, 1, 9); return sum('Quadratics have a lowest point', `The error is E = (w - ${t})² + ${k}. For which w is it smallest?`, t, `The square is 0 at w = ${t}. That leaves E = ${k}.`, [[k, 'That is the smallest error, not the weight.'], [-t, `At w = -${t} the square is ${4 * t * t}.`], [0, `At w = 0 the square is ${t * t}.`]]); },
      (r) => { const spam = pick(r, [20, 50, 40]), hit = between(r, 5, 9) * spam / 10; return sum('Accuracy can deceive', `There are ${spam} spam letters. The model finds ${hit} of them. What share does it find?`, `${100 * hit / spam}%`, `${hit} divided by ${spam}. This is called recall.`, [[`${100 - 100 * hit / spam}%`, 'That is the share it misses.'], [`${hit === 50 ? 25 : hit}%`, `Divide by ${spam} first.`]].filter(([v]) => v !== `${100 * hit / spam}%`).concat([['100%', 'Then it would have to find every one.']])); },
    ],
    quiz: [
      q('Mean, median and outliers', 'Prices are 20, 22, 25, 23 and 500. Which describes a typical price best?', 'The median', 'It is 23. The mean is 118, pulled up by a single value.', ['The mean', 'The 500 pulls it up to 118.'], ['The maximum', 'That is the outlier itself.'], ['The sum', 'The sum of all prices describes no single one.']),
      q('Accuracy can deceive', 'An illness has 1 person in 1000. A test always says "healthy". What is true?', 'It is 99.9% accurate and useless', 'It finds nobody who is ill.', ['It is a good test', 'It misses every single ill person.'], ['Its accuracy is 0.1%', 'It is right about the 999 healthy ones.'], ['It finds every ill person', 'It finds none. It never says "ill".']),
      q('Scores become chances', 'A model gives "cat" 0.51 and "dog" 0.49. What does that tell you?', 'It is very unsure', 'The two chances are nearly the same.', ['It is surely a cat', 'Then the chance would be close to 1.'], ['It is half cat, half dog', 'The chance is about its belief, not about the animal.'], ['It is surely a dog', 'Dog has the lower share, and both are near a half.']),
    ],
  },
  11: {
    name: 'Slopes that teach', about: 'Derivatives, the engine of learning.',
    ideas: [
      idea('The derivative of the error', 'The derivative tells how the error changes when you turn a weight a little. If it is positive, turning up makes things worse. So you turn the other way.', { kind: 'dots', dots: [[-0.9, 0.8], [-0.6, 0.15], [-0.3, -0.25], [0, -0.4], [0.3, -0.25], [0.6, 0.15], [0.9, 0.8]], line: [[-1.4, -0.4], [0, -0.4]], note: 'the tangent becomes level' }),
      idea('Gradient descent', 'The new weight is the old weight minus the learning rate times the derivative. At the lowest point the derivative is nought, and the weight stays where it is.', flow(['derivative', 'times rate', 'subtract', 'repeat'], 'the whole of training')),
      idea('Limits of the step', 'The derivative only holds in a tiny neighbourhood. Take too large a step and the curve has bent away under you. That is why a large learning rate can make the error explode.', bars(['tiny step', 'good step', 'huge step'], [0.6, 0.6, 0.6], [0.5, 0.08, 1], 'the error that is left')),
      idea('Counting possibilities', 'Three discs on three pegs can be placed in three times three times three ways, which is twenty seven. For ten discs there are fifty nine thousand and forty nine. Such growth is why a table is not enough and a model has to find rules.', show('hanoi', '3 to the power of discs')),
    ],
    sums: [
      (r) => { const t = between(r, 1, 6), w = t + between(r, 1, 5); return sum('The derivative of the error', `E(w) = (w - ${t})². What is the derivative at w = ${w}?`, 2 * (w - t), `E'(w) = 2(w - ${t}), and at ${w} that is ${2 * (w - t)}.`, [[(w - t) ** 2, 'That is the error itself.'], [w - t, 'The factor 2 is missing.'], [2 * w, `Do not forget to take away ${t}.`]]); },
      (r) => { const w = between(r, 3, 9), g = between(r, 1, 5) * 2; return sum('Gradient descent', `The weight is ${w}, the derivative is ${g} and the learning rate is 0.1. What is the new weight?`, (w - g / 10).toFixed(1), `${w} - 0.1 × ${g} = ${(w - g / 10).toFixed(1)}.`, [[(w + g / 10).toFixed(1), 'That goes uphill. Subtract.'], [String(w - g), 'The learning rate was left out.']]); },
      (r) => { const n = between(r, 2, 5); return sum('Counting possibilities', `In how many ways can ${n} discs be placed on 3 pegs, if each peg keeps them in order of size?`, 3 ** n, `Each disc has 3 choices: 3 to the power of ${n}.`, [[3 * n, 'The choices multiply, they do not add.'], [n ** 3, 'It is 3 to the power of the discs, not the other way round.'], [3 ** n - 1, 'Every placement counts, the start too.']]); },
    ],
    quiz: [
      q('The derivative of the error', 'The derivative of the error with respect to a weight is 0. What does gradient descent do?', 'It leaves the weight alone', 'The step is the rate times 0.', ['It doubles the weight', 'The step would have to depend on the weight for that.'], ['It sets the weight to 0', 'It subtracts 0. The weight stays.'], ['It reverses the sign of the weight', 'It subtracts rate times derivative, which is zero here.']),
      q('Limits of the step', 'E(w) = w², w = 1, rate = 1. What is w after one step?', '-1', "E'(1) = 2, and 1 - 2 = -1. It jumps to and fro for ever.", ['0', 'That would need a rate of 0.5.'], ['1', 'The derivative is 2 there, so it moves.'], ['2', 'The step goes downhill: 1 minus 1 times 2 is -1.']),
      q('Gradient descent', 'Why is the derivative subtracted and not added?', 'It points uphill, and we want to go down', 'Adding it would increase the error.', ['Because weights are negative', 'Weights can have either sign.'], ['It makes no difference', 'It decides between down and up.'], ['Because the error is negative', 'A squared error is never negative. The direction is the reason.']),
    ],
  },
  12: {
    name: 'Matrices and the chain rule', about: 'A network, written in one line.',
    ideas: [
      idea('A layer is a matrix', 'Put the weights of a layer in a matrix, one row for each neuron. Multiply it by the input vector and you have the outputs of all neurons at once. A network is mostly this, again and again.', show('networks', 'each layer is one matrix')),
      idea('The dot product', 'Each entry of that product is a dot product. It is large when two vectors point the same way, and nought when they are perpendicular. Attention and word maps use it to measure how well two things fit.', show('attention', 'how well do they fit?')),
      idea('The chain rule is backpropagation', 'A network is a function of a function of a function. By the chain rule, the derivatives of the parts multiply. Backpropagation does exactly this, from the last layer back to the first.', { kind: 'flow', boxes: ['x', 'layer 1', 'layer 2', 'error'], backwards: true, note: 'derivatives multiply on the way back' }),
      idea('Bayes and belief', 'How likely is an illness after a positive test? That depends on how rare it is. The theorem of Bayes turns old belief and new evidence into new belief, and that is learning in its purest form.', bars(['before the test', 'after a positive test'], [0.01, 0.01], [0.01, 0.09], 'evidence changes belief')),
    ],
    sums: [
      (r) => { const [a, b, c, d] = [between(r, 1, 5), between(r, -3, 4), between(r, 1, 5), between(r, 1, 4)], v = a * c + b * d; return sum('The dot product', `What is the dot product of (${a}, ${b}) and (${c}, ${d})?`, v, `${a} × ${c} + ${b < 0 ? `(${b})` : b} × ${d} = ${v}.`, [[`(${a * c}, ${b * d})`, 'Now add the two. The result is one number.'], [v + d, 'Multiply the second pair once more.'], [(a + b) * (c + d) === v ? v - 1 : (a + b) * (c + d), 'Multiply matching entries first, then add.']]); },
      (r) => { const [m, n, p] = pick(r, [[3, 4, 2], [5, 2, 3], [2, 6, 4], [10, 64, 1], [4, 3, 5]]); return sum('A layer is a matrix', `A ${m} × ${n} matrix is multiplied by a ${n} × ${p} matrix. What is the size of the result?`, `${m} × ${p}`, `The inner sizes, ${n} and ${n}, have to match and vanish.`, [[`${n} × ${n}`, 'Those are the inner sizes. They vanish.'], [`${p} × ${m}`, 'Rows first: they come from the first matrix.'], [`${m} × ${n}`, 'That is the first matrix. The result takes its columns from the second.']]); },
      (r) => { const a = between(r, 2, 5), b = between(r, 2, 5), x = between(r, 1, 3), v = 2 * a * (a * x + b); return sum('The chain rule is backpropagation', `E = (${a}w + ${b})². What is dE/dw at w = ${x}?`, v, `Outer: 2 × ${a * x + b}. Inner: ${a}. Together ${v}.`, [[2 * (a * x + b), `The inner derivative, ${a}, is missing.`], [(a * x + b) ** 2, 'That is E itself.'], [v + a, 'Multiply once more.']]); },
    ],
    quiz: [
      q('A layer is a matrix', 'A layer has 64 inputs and 10 neurons. How many weights is that, without the biases?', '640', 'A matrix with 10 rows and 64 columns.', ['74', 'Each neuron has a weight for every input, so multiply.'], ['64', 'That is a single neuron.'], ['650', 'That includes the 10 biases. Without them it is 640.']),
      q('The dot product', 'The embeddings of two words have a dot product near 0, though both are long. What does it mean?', 'They have little to do with each other', 'Their directions are nearly perpendicular.', ['They mean the same', 'Then they would point the same way, and the product would be large.'], ['They are opposites', 'Then the product would be strongly negative.'], ['One is much longer than the other', 'Length is not the cause. The directions are at right angles.']),
      q('Bayes and belief', '1% are ill. The test finds 90% of the ill, and wrongly alarms for 9% of the healthy. You test positive. How likely are you ill?', 'About 9%', '0.9 of 100 true alarms against 8.9 false ones: 0.9 / 9.8.', ['90%', 'That is how many of the ill are found, not how many alarms are true.'], ['1%', 'That was before the test. The evidence raises it.'], ['About 50%', 'Out of 1000, 9 ill and about 89 healthy test positive. That is 9 in 98.']),
      q('The chain rule is backpropagation', 'Many layers each have a derivative of about 0.1. What happens to the gradient at the first layer?', 'It nearly vanishes', 'The factors multiply: 0.1 × 0.1 × 0.1 and so on.', ['It grows huge', 'That happens when the factors are above 1.'], ['It stays about 0.1', 'The factors multiply, they are not averaged.'], ['It changes sign at every layer', 'Positive factors keep the sign. They shrink the size.']),
    ],
  },
};

module.exports = { SCHOOL };
