// Talking to a chatbot: one scene for each sentence of the lesson, of its deeper ideas and of its easy words.
const { arrow, bars, chip, chips, loop, model, models, pico, text } = require('../kit');

const bot = (x = 78, more) => loop('machine', x, 30, 32, more);
module.exports = {
  'A chatbot cannot see you, your work or your plans.': [bot(24), model('child', 60, 30, 30, { on: 'you' }), model('exam', 84, 20, 18, { on: 'work' }), model('cross', 44, 20, 14, { on: 'cannot' })],
  'It has only the words you type.': [model('laptop', 26, 30, 34), chip('your words', 62, 28, { tone: 'navy', size: 5.6, on: 'words' })],
  'What you leave out, it has to guess, and it guesses the most common case.': [chip('a present', 20, 22, { tone: 'navy' }), model('question', 44, 24, 20, { on: 'guess' }), bot(72), loop('dice', 90, 16, 16, { on: 'guesses' })],
  'Ask for a recipe and you get any recipe.': [chip('a recipe', 22, 28, { tone: 'navy', size: 5.4 }), arrow(44, 28, 10, { tone: 'grey', on: 'get' }), model('cards', 70, 28, 30, { on: 'any' })],
  'Ask for a dinner for four without nuts, ready in half an hour, and you get one you can use.': [...chips([['for four', 'four'], ['no nuts', 'nuts'], ['30 minutes', 'half']], 16, 14, 0, { tone: 'teal' }).map((c, i) => ({ ...c, y: 14 + 14 * i })), arrow(44, 28, 10, { tone: 'orange', on: 'get' }), model('check', 72, 28, 26, { on: 'use' })],
  'Say what you want, for whom, and how long it should be.': [...chips([['what', 'what', { tone: 'teal' }], ['for whom', 'whom', { tone: 'orange' }], ['how long', 'long', { tone: 'purple' }]], 20, 28, 30, { size: 5.4 })],
  'One example often says more than a long description.': [chip('one example', 24, 28, { tone: 'teal', size: 5.4 }), model('scales', 58, 30, 30, { on: 'more' }), model('book', 86, 28, 22, { on: 'description' })],
  'Show a sentence in the style you like, and ask for more like it.': [chip('Crisp as rain.', 26, 22, { tone: 'navy' }), model('gold_star', 26, 42, 14, { on: 'like' }), arrow(50, 28, 10, { tone: 'orange', on: 'more' }), ...chips([['Bright as dawn.', 'more'], ['Soft as moss.', 'it']], 76, 18, 0, { tone: 'teal' }).map((c, i) => ({ ...c, y: 18 + 16 * i }))],
  'The chatbot continues the pattern it is shown, which is called few shot prompting.': [...chips([['a', 0], ['b', 0], ['a', 0], ['b', 0]], 14, 28, 13, { tone: 'navy', size: 6 }), chip('a', 66, 28, { tone: 'orange', size: 6, on: 'continues' }), bot(86, { on: 'chatbot' })],
  'A large task goes better in parts.': [model('book', 22, 28, 34), arrow(44, 28, 9, { tone: 'grey', on: 'parts' }), ...chips([['1', 'parts'], ['2', 'parts'], ['3', 'parts']], 60, 28, 13, { tone: 'teal', size: 6.5 })],
  'First ask for a plan, then for each part in turn.': [model('rules', 20, 28, 30, { on: 'plan' }), arrow(40, 28, 8, { tone: 'grey', on: 'then' }), ...chips([['part 1', 'each'], ['part 2', 'part'], ['part 3', 'turn']], 58, 14, 0, { tone: 'teal' }).map((c, i) => ({ ...c, y: 14 + 14 * i }))],
  'You can correct the course early, and each answer has less room to go wrong.': [model('compass', 24, 28, 32), arrow(50, 28, 12, { tone: 'orange', on: 'correct', go: [['early', { turn: -25 }]] }), model('target', 80, 28, 28, { on: 'less' })],
  'A chatbot writes what sounds right, and that is not always what is true.': [bot(20), chip('sounds right', 56, 18, { tone: 'orange', on: 'sounds' }), chip('is true?', 56, 40, { tone: 'grey', on: 'true' }), model('question', 84, 38, 16, { on: 'not' })],
  'Check names, numbers, dates and quotes against a source you trust.': [...chips([['names', 'names'], ['numbers', 'numbers'], ['dates', 'dates']], 14, 14, 0, { tone: 'navy' }).map((c, i) => ({ ...c, y: 14 + 14 * i })), model('glass', 46, 28, 22, { on: 'check' }), model('library', 78, 28, 34, { on: 'source' })],
  'The more it matters, the more you check.': [...bars([['matters', 0.3, 0, 'orange', { go: [['more', { v: 0.9 }]] }], ['check', 0.3, 0, 'teal', { go: [['more#2', { v: 0.9 }]] }]], 36, 22, 28, 30, 12)],
  'The first answer is a draft.': [model('notebook', 34, 28, 36), chip('draft', 70, 28, { tone: 'grey', size: 6, on: 'draft' })],
  'Say what you liked and what you did not, and ask again.': [model('happy', 20, 28, 22, { on: 'liked' }), model('sad', 46, 28, 22, { on: 'not' }), model('round_again', 78, 28, 28, { on: 'again' })],
  'Too long, too hard, wrong tone: each such hint moves the next answer closer.': [...chips([['too long', 'long'], ['too hard', 'hard'], ['wrong tone', 'tone']], 16, 14, 0, { tone: 'orange' }).map((c, i) => ({ ...c, y: 14 + 14 * i })), model('dart', 50, 30, 22, { on: 'moves', go: [['closer', { x: 70 }]] }), model('target', 84, 28, 26)],
  // easy words
  'A chatbot cannot see you.': [bot(28), model('child', 70, 30, 32), model('cross', 50, 22, 16, { on: 'cannot' })],
  'It only has the words you type.': [model('laptop', 28, 30, 34), chip('hello', 66, 28, { tone: 'navy', size: 6, on: 'words' })],
  'So tell it what it needs to know.': [model('child', 22, 30, 30), arrow(46, 28, 12, { tone: 'orange', on: 'tell' }), bot(76)],
  'Do not just say dog.': [chip('dog', 34, 28, { tone: 'navy', size: 7 }), model('cross', 66, 28, 22, { on: 'not' })],
  'Say: a short story about a brave dog.': [chip('a short story', 28, 20, { tone: 'teal', size: 5.2, on: 'short' }), chip('a brave dog', 28, 38, { tone: 'teal', size: 5.2, on: 'brave' }), model('dog', 76, 30, 34, { on: 'dog' })],
  'Then it knows what to write.': [bot(30), model('bulb', 56, 18, 18, { on: 'knows' }), model('book', 80, 32, 26, { on: 'write' })],
  'A chatbot can be wrong.': [bot(32), model('cross', 70, 26, 24, { on: 'wrong' })],
  'It still sounds very sure.': [bot(30), model('shades', 30, 22, 18, { on: 'sure' }), model('speaker', 72, 30, 28, { on: 'sounds' })],
  'Ask a grown-up, or look in a book.': [model('doctor', 26, 30, 34, { on: 'ask' }), model('book', 70, 30, 32, { on: 'book' })],
  'Was the answer too hard?': [model('exam', 34, 28, 32), model('sad', 70, 28, 24, { on: 'hard' })],
  'Say so, and ask again.': [model('child', 26, 30, 30), model('round_again', 66, 28, 28, { on: 'again' })],
  'The next answer is often better.': [model('exam', 30, 28, 30), model('happy', 64, 28, 24, { on: 'better' }), model('gold_star', 86, 18, 14, { on: 'better' })],
  // deeper
  'A chatbot continues the text it is given, and that text can set a scene.': [chip('You are a patient teacher.', 34, 18, { tone: 'purple', on: 'scene' }), arrow(34, 34, 8, { tone: 'grey', turn: 90, on: 'continues' }), bot(72, { on: 'chatbot' })],
  'Tell it who it should be, who the reader is, and what it already knows.': [...chips([['who it is', 'who', { tone: 'purple' }], ['who reads', 'reader', { tone: 'orange' }], ['what it knows', 'knows', { tone: 'teal' }]], 18, 28, 32, { size: 5 })],
  'This context steers every word that follows, so it is worth a few sentences before the question.': [chip('context', 18, 28, { tone: 'purple', size: 5.4 }), arrow(38, 28, 10, { tone: 'orange', on: 'steers' }), ...chips([['word', 'every'], ['word', 'word'], ['word', 'follows']], 56, 28, 15, { tone: 'navy' })],
  'A language model gives a chance to every next token, given all the text so far.': [chip('the sky is', 20, 28, { tone: 'navy' }), ...bars([['blue', 0.8, 'chance', 'teal'], ['grey', 0.35, 'chance', 'orange'], ['up', 0.1, 'chance', 'grey']], 52, 22, 15, 28, 9)],
  'Your prompt is that text.': [model('laptop', 28, 30, 34), chip('your prompt', 66, 28, { tone: 'purple', size: 5.6, on: 'prompt' })],
  'Changing its wording changes the chances, which is why two phrasings of one question can bring different answers, and why a clear and complete prompt narrows the answers to the useful ones.': [...bars([['a', 0.4, 0, 'grey', { go: [['clear', { v: 0.1 }]] }], ['b', 0.45, 0, 'grey', { go: [['clear', { v: 0.92 }]] }], ['c', 0.4, 0, 'grey', { go: [['clear', { v: 0.08 }]] }]], 28, 22, 18, 30, 10), model('funnel', 82, 28, 28, { on: 'narrows' })],
};
