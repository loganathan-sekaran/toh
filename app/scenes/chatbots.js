// Tokens, the next word, open books and agents. One scene for each sentence.
const { arrow, bar, bars, chip, chips, dot, grid, line, loop, model, models, panel, pico, text } = require('./kit');

const ask = (words, more) => chip(words, 31, 10, { id: 'ask', tone: 'orange', size: 4.8, ...more });
const word = (list, y = 28, size = 6) => list.map(([w, x, on, tone = 'blue', more], i) => chip(w, x, y, { id: `t${i}`, tone, size, on, ...more }));
const chances = (rows, x = 74) => rows.flatMap(([w, v, on, tone = 'teal'], i) => [text(w, x - 22, 13 + 15 * i, { size: 4.8, on }), bar(x + 6, 13 + 15 * i, 34, 7, { id: `c${i}`, tone, on, from: { v } })]);
const loopOf = (now) => ['think', 'act', 'look'].map((w, i) => chip(w, [50, 78, 22][i], [10, 45, 45][i], { tone: w === now ? 'orange' : 'grey', size: 6 }));

module.exports = {
  // ---- tokens: What does a chatbot read?
  'A chatbot works with numbers, so text has to be cut into pieces, and every piece gets a number.': [loop('cutting', 50, 25, 64), ...['403', '1207', '88'].map((n, i) => text(n, [26, 50, 75][i], 54, { id: `n${i}`, size: 5.6, tone: 'orange', on: ['every', 'piece', 'gets'][i] }))],
  'These pieces are called tokens.': [...word([['un', 24], ['break', 50, undefined, 'orange'], ['able', 78, undefined, 'purple']], 22, 7.5), chip('tokens', 50, 47, { tone: 'navy', size: 7, on: 'tokens', how: 'up' })],
  'A token is often a whole word, and sometimes only part of one.': [chip('house', 26, 26, { tone: 'teal', size: 8, on: 'whole' }), text('a word', 26, 44, { size: 4.6, on: 'word' }), ...word([['play', 66, 'part'], ['ing', 87, 'part', 'orange']], 26, 7), text('parts', 76, 44, { size: 4.6, on: 'part' })],
  // Why not whole words?
  'There are too many words, and new ones appear every day.': [model('library', 26, 28, 40), ...word([['selfie', 64, 'new'], ['emoji', 84, 'appear', 'orange'], ['blog', 72, 'day', 'pink']]).map((a, i) => ({ ...a, y: 12 + 16 * i }))],
  'With a fixed list of words, a new name or a typing mistake could not be read at all.': [model('exam', 18, 28, 34, { on: 'list' }), chip('Zuriel', 58, 17, { tone: 'blue', size: 6, on: 'name' }), chip('helllo', 58, 39, { tone: 'orange', size: 6, on: 'typing' }), model('cross', 86, 17, 14, { on: 'not' }), model('cross', 86, 39, 14, { id: 'c2', on: 'not' })],
  'Pieces can build any word.': [...word([['Zu', 26], ['ri', 50, undefined, 'orange'], ['el', 74, undefined, 'purple']], 24, 8).map((a, i) => ({ ...a, go: [['build', { x: 36 + 14.5 * i }]] })), model('check', 88, 24, 16, { on: 'any' })],
  // Why not single letters?
  'With letters you can write everything, but a text becomes very long, and a single letter means almost nothing.': [...'once upon a time'.split('').map((l, i) => (l === ' ' ? null : chip(l, 8 + 5.6 * i, 20, { id: `ch${i}`, tone: 'blue', size: 3.8, on: 0.05 + 0.025 * i }))).filter(Boolean), arrow(50, 33, 84, { tone: 'red', on: 'long', how: 'left' }), chip('t', 38, 48, { tone: 'grey', size: 7, on: 'single' }), text('= ?', 58, 48, { size: 7, on: 'nothing' })],
  'The model would have to read five times as many steps to get to the point.': [model('snail', 14, 14, 18), bar(60, 14, 70, 7, { id: 'letters', tone: 'red', on: 'five' }), text('letters', 60, 24, { size: 4.2, on: 'five' }), bar(60, 40, 70, 7, { id: 'pieces', tone: 'green', on: 'many', from: { v: 0.2 } }), text('pieces', 60, 50, { size: 4.2, on: 'many' }), model('check', 14, 40, 15, { on: 'point' })],
  // Join the most common pair
  'Start with letters.': word([...'lower'].map((l, i) => [l, 22 + 14 * i, 0.1 + 0.15 * i])),
  'Count which two neighbours stand together most often, and join them into one piece.': [...word([['l', 22], ['o', 36], ['w', 50], ['e', 64], ['r', 78]], 20).map((a, i) => (i > 2 ? { ...a, off: 'join' } : a)), panel(71, 20, 28, 17, { hollow: true, tone: 'orange', on: 'two' }), text('e r   × 90', 50, 42, { size: 5.6, on: 'often' }), chip('er', 71, 20, { tone: 'orange', size: 7, on: 'join' })],
  'Count again, and join again.': [...word([['l', 22], ['o', 36], ['w', 50], ['er', 71, undefined, 'orange']], 20).map((a, i) => (i < 2 ? { ...a, off: 'join' } : a)), chip('lo', 29, 20, { tone: 'orange', size: 7, on: 'join' }), model('round_again', 50, 45, 18, { go: [['again', { r: 180 }], ['again#2', { r: 360 }]] })],
  'After many rounds, common words are whole.': [chip('lower', 30, 26, { tone: 'green', size: 9, on: 'common' }), chip('the', 60, 18, { tone: 'green', size: 7, on: 'words' }), chip('and', 82, 34, { tone: 'green', size: 7, on: 'whole' }), model('check', 60, 45, 15, { on: 'whole' })],
  'This is called byte pair encoding.': [...word([['l', 14], ['o', 26]], 24), arrow(41, 24, 9, { tone: 'orange' }), chip('lo', 58, 24, { tone: 'orange', size: 8 }), chip('byte pair encoding', 50, 48, { tone: 'purple', size: 5.6, on: 'byte', how: 'up' })],
  // Blind to letters
  'Once strawberry is cut into pieces, the model sees piece numbers and no letters.': [model('strawberry', 12, 28, 24), ...word([['straw', 42, 'cut', 'pink'], ['berry', 70, 'cut', 'pink']], 18, 6.5), text('496', 42, 38, { size: 7, on: 'numbers' }), text('1175', 70, 38, { size: 7, on: 'numbers' }), model('eye', 90, 38, 13, { on: 'sees' })],
  'That is why chatbots have trouble counting the letters in a word.': [model('phone', 18, 28, 40), chip('how many r?', 62, 16, { tone: 'orange', size: 5.6, on: 'counting' }), chip('2 ... ?', 62, 38, { tone: 'red', size: 6.5, on: 'letters' }), model('strawberry', 88, 28, 16)],
  'It is not stupidity.': [pico('think', 34, 30, 42), text('496   1175', 76, 26, { size: 6 })],
  'They never saw them.': [text('496    1175', 30, 28, { size: 6 }), model('shades', 72, 28, 32, { on: 'never', how: 'down' }), text('r r r', 72, 53, { size: 5, on: 'saw' })],
  // Some languages cost more
  'The pieces fit the texts they were learned from.': [model('library', 26, 28, 38), model('puzzle', 74, 28, 32, { on: 'fit' })],
  'A language that was rare in those texts is cut into crumbs.': [model('globe', 18, 28, 32, { on: 'language' }), model('scissors', 46, 28, 20, { on: 'cut' }), model('crumbs', 78, 30, 34, { on: 'crumbs' })],
  'It then takes longer to read and to write, and costs more, for exactly the same message.': [model('envelope', 14, 28, 22), ...bars([['common', 0.25, 'longer', 'green'], ['rare', 0.9, 'longer', 'red']], 42, 26, 20, 34, 12), model('clock', 80, 18, 18, { on: 'write' }), ...models([['coin'], ['coin'], ['coin']], 74, 42, 8, 13, { on: 'costs' })],

  // ---- nextword: One word at a time
  'Once upon a.': chips([['Once', 'once'], ['upon', 'upon'], ['a', 'a']], 18, 28, 23, { tone: 'blue', size: 6.4 }),
  'You can feel the next word coming.': [...chips([['Once'], ['upon'], ['a']], 18, 28, 23, { tone: 'blue', size: 6.4 }), chip('time', 84, 28, { tone: 'orange', size: 6.4, on: 'next', how: 'right' })],
  'A language model does just this.': [model('phone', 24, 28, 42, { on: 'language' }), chip('a . . . time', 70, 28, { tone: 'orange', size: 6.5, on: 'this' })],
  'It looks at the text so far and gives every word it knows a chance of coming next.': [chip('Once upon a', 22, 28, { tone: 'blue', size: 4.8 }), model('eye', 22, 44, 16, { on: 'looks' }), ...chances([['time', 0.86, 'gives', 'green'], ['hill', 0.3, 'word'], ['bus', 0.06, 'knows']])],
  // Writing is guessing again and again
  'To write a sentence, it draws a word, adds it to the text, and guesses the next.': [loop('writing', 36, 26, 64), loop('dice', 85, 28, 26, { on: 'draws' }), text('and again', 36, 52, { size: 4.4, on: 'next' })],
  'It never plans the whole sentence.': [model('world_map', 34, 28, 40), model('cross', 34, 28, 26, { on: 'never' }), chip('one step', 78, 28, { tone: 'orange', size: 5.6, on: 'whole' })],
  'A chatbot answers you in the same way, one small piece after another.': [model('phone', 16, 28, 40), ...chips([['Hel', 'one'], ['lo', 'small'], ['there', 'piece'], ['!', 'another']], 38, 28, 16, { tone: 'teal', size: 6 })],
  // Facts come along by accident
  'Nobody teaches it geography.': [model('globe', 34, 28, 40), model('writer', 76, 30, 34), model('cross', 76, 28, 22, { on: 'nobody' })],
  'But to guess the word after the capital of France is, it has to store that it is Paris.': [chip('The capital of France is', 36, 14, { tone: 'blue', size: 4.8, on: 'guess' }), chip('Paris', 84, 14, { tone: 'green', size: 6, on: 'Paris' }), model('city', 74, 41, 28, { on: 'Paris' }), model('shelf', 24, 40, 26, { on: 'store' })],
  'Facts are a by product of guessing well.': [loop('writing', 34, 26, 58), arrow(68, 26, 9, { tone: 'orange', on: 'by' }), model('book', 86, 26, 26, { on: 0 }), chip('a fact', 86, 50, { tone: 'green', on: 'well' })],
  // How far back it can see
  'It only sees the last few words.': [...['Long', 'ago', 'a', 'fox', 'ran', 'to', 'the'].map((w, i) => chip(w, 9 + 13.6 * i, 28, { id: `f${i}`, tone: i > 2 ? 'teal' : 'grey', size: 4.4, ...(i > 2 ? {} : { go: [['last', { o: 0.3 }]] }) })), panel(70.5, 28, 56, 17, { hollow: true, tone: 'orange', on: 'last' })],
  'This is called its context.': [...['Long', 'ago', 'a', 'fox', 'ran', 'to', 'the'].map((w, i) => chip(w, 9 + 13.6 * i, 28, { id: `f${i}`, tone: i > 2 ? 'teal' : 'grey', size: 4.4, from: { o: i > 2 ? 1 : 0.3 } })), panel(70.5, 28, 56, 17, { hollow: true, tone: 'orange' }), chip('context', 70, 48, { tone: 'purple', size: 6, on: 'context', how: 'up' })],
  'What lies further back does not exist for it.': [...['Long', 'ago', 'a', 'fox', 'ran', 'to', 'the'].map((w, i) => chip(w, 9 + 13.6 * i, 28, { id: `f${i}`, tone: i > 2 ? 'teal' : 'grey', size: 4.4, from: { o: i > 2 ? 1 : 0.3 }, ...(i > 2 ? {} : { go: [['not', { o: 0 }]] }) })), panel(70.5, 28, 56, 17, { hollow: true, tone: 'orange' }), text('?', 22, 28, { size: 10, on: 'exist' })],
  'When a long chat seems to forget how it began, this is often the reason.': [model('phone', 26, 28, 42), chip('What was my name?', 70, 16, { tone: 'orange', size: 4.6, on: 'forget' }), pico('think', 74, 39, 30, { on: 'began' })],
  // Temperature
  'Should it always take the likeliest word?': [...chances([['time', 0.86, undefined, 'green'], ['hill', 0.3], ['bus', 0.06]], 56), model('question', 92, 28, 18, { on: 'likeliest' })],
  'Then it always says the same.': [0, 1, 2].map((i) => chip('Once upon a time', 50, 12 + 17 * i, { id: `sm${i}`, tone: 'grey', size: 5.6, on: ['then', 'always', 'same'][i] })),
  'The temperature decides how much it dares.': [loop('nextword', 34, 30, 48, { on: 'temperature' }), arrow(74, 28, 30, { turn: -90, tone: 'red', on: 'dares' })],
  'Low is safe and dull.': [bar(24, 28, 9, 42, { id: 'temp', up: true, tone: 'blue', from: { v: 0.15 } }), chip('time', 58, 20, { tone: 'grey', size: 7, on: 'safe' }), chip('time', 58, 40, { id: 't2', tone: 'grey', size: 7, on: 'safe' }), model('calm', 86, 28, 20, { on: 'dull' })],
  'High is lively, and sooner or later nonsense.': [bar(24, 28, 9, 42, { id: 'temp', up: true, tone: 'red', from: { v: 0.95 } }), chip('hill', 54, 14, { tone: 'orange', size: 7, on: 'lively' }), chip('moonbus', 62, 32, { tone: 'pink', size: 7, on: 'later', from: { r: -8 } }), chip('blorp', 54, 50, { tone: 'red', size: 6, on: 'nonsense', from: { r: 6 } }), model('happy', 88, 20, 18, { on: 'lively' })],
  // Why it makes things up
  'Ask for the capital of Atlantis.': [ask('Capital of Atlantis?', { x: 50 }), model('world_map', 50, 39, 40), model('glass', 50, 37, 20, { on: 'Atlantis' })],
  'It never read about one.': [model('library', 34, 30, 40), model('glass', 34, 28, 22, { id: 'g', from: { x: 26 }, go: [['read', { x: 42 }]] }), model('cross', 78, 28, 24, { on: 'never' })],
  'But it has to give some next word, and a city sounds right.': [chip('The capital is . . .', 30, 14, { tone: 'blue', size: 5 }), chip('Meropolis', 78, 14, { tone: 'orange', size: 5.4, on: 'word' }), model('city', 72, 40, 30, { on: 'city' })],
  'A confident invention like this is called a hallucination.': [model('city', 26, 26, 34, { from: { o: 0.55 } }), pico('idea', 70, 26, 34, { on: 'confident' }), chip('hallucination', 50, 54, { tone: 'purple', size: 5.6, on: 'hallucination', how: 'up' })],
  // From here to a chatbot
  'A chatbot has billions of weights and has read a large part of the internet.': [model('phone', 16, 28, 38), ...Array.from({ length: 9 }, (_, i) => model('knob', 38 + 9 * (i % 3), 18 + 10 * Math.floor(i / 3), 8, { id: `k${i}`, on: 'billions' })), model('globe', 80, 28, 34, { on: 'read' })],
  'Afterwards it is trained with help from people, to be useful and polite.': [model('phone', 24, 28, 38), model('writer', 54, 30, 32, { on: 'people' }), model('happy', 82, 18, 20, { on: 'polite' }), model('check', 82, 42, 15, { on: 'useful' })],
  'But underneath it still guesses the next piece.': [model('phone', 16, 27, 38), loop('writing', 64, 24, 58, { on: 'guesses' }), chip('next?', 64, 52, { tone: 'orange', size: 5.6, on: 'next', how: 'up' })],
  // ---- rag: An exam with open books
  'A model that answers from memory is like a student without books.': [model('child', 32, 32, 38), model('exam', 62, 28, 28, { on: 'student' }), model('book', 86, 28, 24), model('cross', 86, 28, 18, { on: 'without' })],
  'It mixes things up and invents the rest.': [model('child', 24, 32, 36), chip('1492?', 58, 14, { tone: 'orange', size: 6, on: 'mixes' }), chip('1942?', 80, 26, { tone: 'pink', size: 6, on: 'up' }), chip('1249!', 62, 43, { tone: 'red', size: 6, on: 'invents' })],
  'Let it look things up first, and it only has to read and repeat.': [model('child', 22, 32, 36), model('book', 56, 28, 32, { on: 'look', how: 'right' }), model('glass', 58, 28, 18, { on: 'up' }), chip('1492', 85, 28, { tone: 'green', size: 6.5, on: 'repeat' })],
  // Fetch, then answer
  'First, search the library for notes that fit the question.': [ask('When?', { x: 13, y: 28 }), loop('searching', 52, 28, 46, { on: 0 }), model('notebook', 88, 28, 20, { on: 'notes', how: 'left' })],
  'Then hand those notes to the model together with the question.': [model('notebook', 14, 20, 20, { go: [['model', { x: 36, y: 20, hop: 8 }]] }), ask('When?', { x: 14, y: 44, go: [['question', { x: 38, y: 42 }]] }), arrow(56, 30, 9, { tone: 'orange', on: 'hand' }), loop('machine', 80, 30, 36)],
  'Then let it answer.': [model('notebook', 14, 20, 20), ask('When?', { x: 14, y: 44 }), loop('machine', 50, 30, 36), chip('In 1492.', 86, 28, { tone: 'green', size: 5.4, on: 'answer' })],
  'This is called retrieval augmented generation, or rag for short.': [model('library', 16, 22, 26, { on: 'retrieval' }), text('+', 34, 22, { size: 8, on: 'augmented' }), loop('machine', 54, 22, 28, { on: 'augmented' }), text('=', 73, 22, { size: 8, on: 'generation' }), chip('answer', 87, 22, { tone: 'green', on: 'generation' }), chip('RAG', 50, 48, { tone: 'purple', size: 8, on: 'rag', how: 'up' })],
  // Finding by meaning
  'You ask for a physician, but the note says doctor.': [chip('physician', 24, 28, { tone: 'orange', size: 6, on: 'physician' }), text('?', 48, 28, { size: 9, on: 'but' }), model('notebook', 74, 26, 32, { on: 'note' }), chip('doctor', 74, 28, { tone: 'blue', size: 5.4, on: 'doctor' })],
  'Comparing letters finds nothing.': [chip('physician', 26, 18, { tone: 'orange', size: 7 }), chip('doctor', 26, 42, { tone: 'blue', size: 7 }), text('≠', 58, 30, { size: 12, tone: 'red', on: 'letters' }), model('cross', 82, 30, 22, { on: 'nothing' })],
  'So question and notes are turned into numbers that stand for their meaning, and the closest notes are taken.': [panel(50, 30, 90, 52, { tone: 'navy' }), chip('physician', 30, 22, { tone: 'orange', size: 4.8, on: 'question', go: [['numbers', { text: '0.9 0.2' }], ['closest', { text: 'physician' }]] }), chip('doctor', 36, 36, { tone: 'blue', size: 4.8, on: 'notes', go: [['numbers', { text: '0.8 0.3' }], ['closest', { text: 'doctor' }]] }), chip('cinema', 76, 16, { tone: 'grey', size: 4.8, on: 'notes', go: [['numbers', { text: '0.1 0.7' }], ['closest', { text: 'cinema' }]] }), chip('bakery', 72, 44, { tone: 'grey', size: 4.8, on: 'notes', go: [['numbers', { text: '0.2 0.9' }], ['closest', { text: 'bakery' }]] }), panel(33, 29, 48, 30, { hollow: true, tone: 'green', on: 'closest' })],
  // How many notes?
  'Fetch only one, and the right one may be missing.': [model('notebook', 28, 28, 28, { on: 'one' }), model('notebook', 72, 28, 28, { id: 'right', on: 'right', from: { o: 0.3 } }), text('?', 72, 28, { size: 13, tone: 'red', on: 'missing' })],
  'Fetch fifty, and the model has to dig through a heap of paper, which is slow and costly.': [...Array.from({ length: 12 }, (_, i) => model('notebook', 12 + 8 * (i % 5) + 3 * Math.floor(i / 5), 44 - 13 * Math.floor(i / 5), 16, { id: `h${i}`, on: 0.05 + 0.03 * i, how: 'down' })), model('snail', 72, 20, 20, { on: 'slow' }), model('coin', 74, 43, 17, { on: 'costly' }), model('coin', 86, 43, 17, { id: 'c2', on: 'costly' })],
  'A handful is usual.': [...models([['notebook', 'handful'], ['notebook', 'handful'], ['notebook', 'is'], ['notebook', 'usual']], 16, 28, 18, 24), model('check', 88, 28, 17, { on: 'usual' })],
  // Being allowed not to know
  'Is there a cinema in Millbury?': [ask('Cinema in Millbury?', { x: 50 }), model('city', 50, 40, 36, { on: 'Millbury' })],
  'No note says so.': [ask('Cinema in Millbury?', { x: 50 }), ...models([['notebook'], ['notebook'], ['notebook']], 28, 38, 22, 24), model('cross', 50, 38, 24, { on: 'no' })],
  'A good system must be allowed to answer, I do not know.': [ask('Cinema in Millbury?'), pico('oops', 24, 38, 32, { on: 0 }), chip('I do not know.', 68, 34, { tone: 'green', size: 6, on: 'I' })],
  'Otherwise it takes the closest note and talks nonsense with great confidence.': [ask('Cinema in Millbury?'), model('notebook', 14, 40, 22, { on: 'closest' }), chip('bakery', 14, 40, { tone: 'grey', size: 3.8, on: 'note' }), pico('idea', 46, 38, 30, { on: 'talks' }), chip('At the bakery!', 79, 34, { tone: 'red', size: 4.2, on: 'nonsense' })],
  // Why people like it
  'New facts need no new training.': [model('notebook', 24, 28, 32, { on: 'facts' }), chip('new', 24, 50, { tone: 'orange', on: 'new' }), model('round_again', 72, 28, 32), model('cross', 72, 28, 24, { on: 'no' })],
  'You add a note, and it is known.': [model('library', 66, 28, 42), model('notebook', 18, 28, 20, { go: [['add', { x: 40 }], ['known', { x: 60 }]] }), model('check', 91, 14, 13, { on: 'known' })],
  'And the model can show which note it used, so you can check it.': [chip('In 1492.', 26, 18, { tone: 'green', size: 6 }), arrow(48, 24, 14, { turn: 15, tone: 'orange', on: 'show' }), model('notebook', 72, 28, 32, { on: 'note' }), model('glass', 78, 34, 22, { on: 'check' })],
  'You cannot do that with an answer from memory.': [chip('In 1492.', 26, 28, { tone: 'grey', size: 6 }), arrow(48, 28, 10, { tone: 'grey' }), model('question', 74, 28, 32, { on: 'memory' })],

  // ---- agent: From talking to doing
  'A chatbot answers.': [model('phone', 30, 28, 42), chip('Hello!', 70, 28, { tone: 'teal', size: 7.5, on: 'answers' })],
  'An agent does something.': [loop('agent', 40, 30, 56, { on: 'agent' }), model('wrench', 84, 28, 24, { on: 'does' })],
  'You give it a goal, such as find out what breakfast costs, and it decides for itself which steps to take, one after another.': [model('flag', 88, 22, 28, { on: 'goal' }), chip('breakfast costs?', 24, 8, { tone: 'orange', on: 'breakfast' }), ...['find', 'ask', 'add'].map((w, i) => chip(w, 14 + 25 * i, 44 - 8 * i, { tone: 'teal', size: 5, on: ['steps', 'one', 'another'][i] }))],
  // Think, act, look
  'It works in a loop.': [...loopOf(null), ...[[66, 24, 52], [50, 47, 180], [34, 24, -52]].map(([x, y, turn], i) => arrow(x, y, 17, { id: `lp${i}`, turn, tone: 'orange', on: ['works', 'in', 'loop'][i] }))],
  'Think, what is still missing?': [...loopOf('think'), pico('think', 50, 36, 32)],
  'Act, use one tool.': [...loopOf('act'), model('calculator', 50, 35, 28, { on: 'tool' })],
  'Look, what came back?': [...loopOf('look'), model('envelope', 50, 34, 26, { on: 'came' }), model('glass', 54, 36, 16, { on: 'back' })],
  'Then it thinks again.': [...loopOf('think'), model('round_again', 50, 35, 26, { go: [['again', { r: 360 }]] })],
  'This goes on until nothing is missing.': [...loopOf(null), model('check', 50, 34, 26, { on: 'nothing' })],
  // Tools
  'A language model is poor at sums and does not know the prices of today.': [model('phone', 16, 28, 40), chip('17 × 23 = 401?', 62, 16, { tone: 'red', size: 5.4, on: 'sums' }), model('coin', 48, 40, 18, { on: 'prices' }), text('?', 64, 40, { size: 9, on: 'today' })],
  'So you give it tools, like a calculator, a price list, or a web search.': [model('wrench', 50, 28, 32, { on: 'give', off: 'calculator' }), model('calculator', 20, 28, 34, { on: 'calculator' }), model('exam', 50, 28, 34, { on: 'price' }), model('globe', 80, 28, 32, { on: 'web' }), model('glass', 90, 38, 15, { on: 'search' })],
  'It decides which tool to use, and when.': [loop('agent', 50, 22, 36), model('calculator', 16, 38, 26), model('globe', 84, 38, 26), panel(16, 38, 26, 34, { hollow: true, tone: 'orange', on: 'use' }), model('clock', 50, 50, 13, { on: 'when' })],
  // Keeping things in mind
  'What it finds out must be kept somewhere.': [model('notebook', 72, 28, 36), chip('egg 2', 22, 28, { tone: 'orange', size: 6, go: [['kept', { x: 50 }], ['somewhere', { x: 73 }]] })],
  'If its memory is too small, it forgets the first price while looking up the second.': [panel(50, 28, 28, 22, { tone: 'navy', on: 'memory' }), chip('egg 2', 50, 28, { tone: 'orange', size: 5.6, on: 'small', go: [['forgets', { x: 18, y: 48, o: 0.25 }]] }), chip('milk 1', 84, 28, { tone: 'teal', size: 5.6, on: 'looking', go: [['second', { x: 50 }]] })],
  'It looks up the first again, and forgets the second.': [panel(50, 28, 28, 22, { tone: 'navy' }), chip('milk 1', 50, 28, { tone: 'teal', size: 5.6, go: [['again', { x: 84 }], ['forgets', { x: 84, y: 48, o: 0.25 }]] }), chip('egg 2', 18, 28, { tone: 'orange', size: 5.6, go: [['again', { x: 50 }]] })],
  'Round and round.': [chip('egg 2', 18, 28, { tone: 'orange', size: 5.6 }), chip('milk 1', 82, 28, { tone: 'teal', size: 5.6 }), model('round_again', 50, 28, 34, { go: [['and', { r: 180 }], ['round#2', { r: 360 }]] })],
  // Knowing when to stop
  'An agent must stop when the goal is reached, and also when it is getting nowhere.': [model('stop', 50, 26, 36, { on: 'stop' }), model('flag', 14, 28, 26, { on: 'goal' }), model('round_again', 86, 28, 24, { on: 'nowhere' })],
  'So it is given a limit of turns.': [text('turn', 24, 14, { size: 5 }), ...['1', '2', '3', '4', '5'].map((n, i) => chip(n, 14 + 14 * i, 30, { tone: 'teal', size: 6.5, on: 0.2 + 0.12 * i })), model('stop', 88, 28, 22, { on: 'limit' })],
  'When the limit is reached, a person should take a look.': [model('stop', 24, 26, 32), model('writer', 60, 30, 36, { on: 'person', how: 'right' }), model('glass', 84, 28, 22, { on: 'look' })],
  // A small slip travels far
  'If one price is wrong, everything after it is wrong too, however neat the sum.': [chip('egg 20', 16, 28, { tone: 'red', size: 5.4, on: 'price' }), text('+', 32, 28), chip('milk 1', 47, 28, { tone: 'teal', size: 5.4 }), text('=', 62, 28), chip('21', 77, 28, { tone: 'red', size: 6.5, on: 'after' }), model('cross', 91, 28, 13, { on: 'wrong#2' })],
  'The more steps, the more chances for a slip.': [...bars([['1 step', 0.95, 'steps', 'green'], ['5', 0.77, 'the#2', 'green'], ['10', 0.6, 'more#2', 'orange'], ['20', 0.36, 'slip', 'red']], 20, 27, 20, 36, 12)],
  'So check the results, above all before an agent buys or deletes something.': [model('glass', 18, 26, 28, { on: 'check' }), model('coin', 48, 28, 22, { on: 'buys' }), model('trash', 74, 28, 30, { on: 'deletes' }), model('stop', 92, 12, 13, { on: 'above' })],
};
