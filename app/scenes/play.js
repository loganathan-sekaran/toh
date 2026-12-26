// The maze, chess, and the forger and the detective. One scene for each sentence.
const { arrow, bar, bars, chip, chips, cloud, dot, grid, line, loop, model, models, panel, pico, text } = require('./kit');

// squares in a row on the way to the goal, with what each is worth
const way = (worth, on = []) => [...[0, 1, 2, 3].flatMap((i) => [panel(13 + 19 * i, 28, 17, 17, { id: `sq${i}`, tone: 'navy' }), ...(worth[i] ? [text(worth[i], 13 + 19 * i, 28, { id: `v${i}`, size: 6, tone: 'green', on: on[i] })] : [])]), model('gold_star', 89, 28, 17)];
const piece = (name, x, y, size, more) => model(`${name}_white`, x, y, size, more);
const dark = (name, x, y, size, more) => model(`${name}_black`, x, y, size, more);
const CLOUDS = [[24, 14], [76, 14], [24, 46], [76, 46]];
const real = (more) => CLOUDS.flatMap(([x, y], i) => cloud('blue', [[x - 6, y], [x + 1, y - 5], [x + 6, y + 2], [x - 1, y + 5]], `r${i}-`, { size: 4, ...more }));

module.exports = {
  // ---- maze: Learning from reward
  'Nobody shows it the way.': [loop('maze', 40, 30, 54), model('world_map', 84, 28, 24), model('cross', 84, 28, 18, { on: 'nobody' })],
  'It moves, and sometimes something good or bad happens.': [loop('maze', 28, 30, 46), model('gold_star', 70, 20, 20, { on: 'good' }), model('pit', 82, 42, 24, { on: 'bad' })],
  'The goal is worth one point, a pit costs one, and every move costs a tiny bit.': [model('gold_star', 18, 24, 24, { on: 'goal' }), chip('+1', 18, 48, { tone: 'green', size: 7, on: 'point' }), model('pit', 50, 27, 28, { on: 'pit' }), chip('−1', 50, 48, { tone: 'red', size: 7, on: 'costs' }), arrow(82, 26, 18, { tone: 'orange', on: 'move' }), chip('−0.01', 82, 48, { tone: 'grey', size: 6, on: 'tiny' })],
  'That is all it is ever told.': [...chips([['+1', undefined, { tone: 'green' }], ['−1', undefined, { tone: 'red' }], ['−0.01', undefined, { tone: 'grey' }]], 11, 28, 18, { size: 5.4 }), loop('machine', 80, 30, 34, { on: 'told' })],
  // Four notes for every square
  'For each square it keeps four numbers, one for each way it could go.': [panel(50, 30, 26, 26, { tone: 'navy' }), ...[[50, 7, -90, '0.2'], [76, 30, 0, '0.7'], [50, 53, 90, '0.1'], [24, 30, 180, '0.3']].flatMap(([x, y, turn, v], i) => [text(v, x + (i === 1 ? 11 : i === 3 ? -11 : 14), y, { id: `q${i}`, size: 5.5, tone: 'orange', on: ['four', 'numbers', 'each#2', 'way'][i] }), arrow(x, y, 9, { id: `a${i}`, turn, tone: 'teal', on: ['four', 'numbers', 'each#2', 'way'][i], how: 'fade' })]), model('notebook', 50, 30, 18, { on: 'keeps' })],
  'Each number is a guess of how well things will turn out if it goes that way.': bars([['up', 0.2, 'number'], ['right', 0.7, 'guess', 'green'], ['down', 0.1, 'well'], ['left', 0.3, 'way']], 20, 27, 20, 38, 12),
  'These guesses are called Q values.': [...bars([['up', 0.2], ['right', 0.7, undefined, 'green'], ['down', 0.1], ['left', 0.3]], 12, 27, 14, 34, 9), chip('Q values', 79, 28, { tone: 'purple', size: 6.5, on: 'Q' })],
  // News travels backwards
  'The square beside the goal learns first, because the reward is right there.': way([null, null, null, '0.9'], [null, null, null, 'learns']),
  'Next time, the square before it learns that it leads to a good square.': [...way([null, null, '0.8', '0.9'], [null, null, 'learns']), arrow(60, 46, 14, { turn: 180, tone: 'green', on: 'leads', how: 'right' })],
  'So the good news spreads back to the start, step by step.': [...way(['0.6', '0.7', '0.8', '0.9'], ['step', 'back']), arrow(50, 47, 70, { turn: 180, tone: 'green', on: 'spreads', how: 'right' })],
  // Patience
  'A reward far away is worth less than one close by.': [pico('point', 12, 32, 24), model('gold_star', 34, 30, 24, { on: 'close' }), model('gold_star', 86, 26, 11, { id: 'far', on: 'far' }), line(60, 50, 62, { tone: 'grey', on: 'away', how: 'left' })],
  'Each move back, the value shrinks a little.': [...bars([['4 away', 0.65, 'little', 'green'], ['3', 0.73, 'shrinks', 'green'], ['2', 0.81, 'back', 'green'], ['1 away', 0.9, 0, 'green']], 14, 28, 19, 36, 12), model('gold_star', 90, 26, 16)],
  'So of two routes to the same goal, the shorter one looks better.': [model('house', 10, 30, 16), model('gold_star', 90, 30, 17), arrow(50, 30, 58, { tone: 'green', on: 'shorter' }), line(20, 45, 14, { id: 'd1', turn: 60, tone: 'grey', on: 'two', how: 'fade' }), line(50, 51, 54, { id: 'd2', tone: 'grey', on: 'two', how: 'fade' }), line(80, 45, 14, { id: 'd3', turn: -60, tone: 'grey', on: 'two', how: 'fade' }), model('check', 50, 15, 15, { on: 'better' })],
  'The shrinking is called the discount.': [...[19, 15, 11, 8].map((s, i) => model('coin', 16 + 19 * i, 24, s, { id: `c${i}`, on: 0.1 + 0.1 * i })), text('× 0.9 each step', 44, 43, { size: 4.4, on: 'shrinking' }), chip('discount', 82, 43, { tone: 'purple', size: 6, on: 'discount' })],
  // Explore or exploit
  'Should it take the best way it knows, or try something new?': [pico('think', 50, 36, 34), arrow(24, 28, 22, { turn: 180, tone: 'green', on: 'best', how: 'right' }), chip('best known', 20, 14, { tone: 'green', on: 'knows' }), arrow(76, 28, 22, { id: 'new', tone: 'orange', on: 'new', how: 'left' }), chip('new', 80, 14, { tone: 'orange', on: 'new' })],
  'Always taking the best way may miss a shorter one.': [model('house', 10, 30, 16), model('gold_star', 90, 30, 17), line(20, 45, 14, { id: 'd1', turn: 60, tone: 'green' }), line(50, 51, 54, { id: 'd2', tone: 'green' }), line(80, 45, 14, { id: 'd3', turn: -60, tone: 'green' }), arrow(50, 30, 58, { tone: 'orange', on: 'shorter', how: 'fade' }), chip('never tried', 50, 17, { tone: 'orange', on: 'one' })],
  'Always trying something new never makes use of what it knows.': [loop('nextword', 28, 30, 38, { on: 'trying' }), model('notebook', 72, 28, 34), model('padlock', 72, 30, 18, { on: 'never' })],
  'It needs a bit of both.': [model('scales', 50, 32, 50), chip('best', 28, 12, { tone: 'green', size: 5.6, on: 'bit' }), chip('new', 72, 12, { tone: 'orange', size: 5.6, on: 'both' })],
  // Playing safe
  'If the floor is slippery, the shortest way along the pits is a bad idea.': [model('house', 9, 26, 15), model('gold_star', 91, 26, 15), arrow(50, 26, 60, { tone: 'red', on: 'shortest' }), ...[26, 50, 74].map((x, i) => model('pit', x, 45, 20, { id: `pit${i}`, on: 'pits' })), text('~ slippery ~', 50, 12, { size: 4.6, tone: 'blue', on: 'slippery' }), model('cross', 50, 26, 15, { on: 'bad' })],
  'The learner finds that out for itself.': [loop('machine', 34, 30, 42), model('bulb', 76, 26, 32, { on: 'finds' })],
  'It falls in a few times, and then prefers the longer way round.': [...[34, 66].map((x, i) => model('pit', x, 46, 20, { id: `pit${i}` })), model('marble', 24, 24, 9, { go: [['falls', { x: 34, y: 42 }], ['times', { x: 24, y: 24 }], ['prefers', { x: 36, y: 10 }], ['longer', { x: 60, y: 10 }], ['round', { x: 80, y: 24 }]] }), model('gold_star', 91, 26, 15), model('house', 9, 26, 15)],

  // ---- chess: Only the result counts
  'In the maze there was a reward at the goal.': [loop('maze', 34, 30, 50), model('gold_star', 78, 28, 28, { on: 'reward' })],
  'In chess it comes at the very end, after perhaps a hundred moves.': [loop('chess', 26, 28, 44), text('1  2  3  . . .', 66, 20, { size: 6, on: 'comes' }), text('100', 66, 38, { size: 9, tone: 'orange', on: 'hundred' }), model('gold_star', 88, 38, 15, { on: 'moves' })],
  'You won, or you lost.': [piece('king', 28, 28, 40), chip('won', 28, 53, { tone: 'green', size: 5, on: 'won' }), dark('king', 72, 32, 40, { from: { r: 80 }, on: 'lost' }), chip('lost', 72, 53, { tone: 'red', size: 5, on: 'lost' })],
  'Which move was the good one?': [...models([['pawn_white', 0], ['knight_white', 'move'], ['bishop_white', 'was'], ['queen_white', 'good']], 16, 26, 19, 24), model('question', 90, 26, 22, { on: 'one' })],
  'Nobody says.': [...models([['pawn_white'], ['knight_white'], ['bishop_white'], ['queen_white']], 16, 26, 19, 24), model('question', 90, 26, 22), chip('. . .', 50, 50, { tone: 'grey', on: 'says' })],
  'That makes chess one of the great tests for learning by reward.': [loop('chess', 32, 30, 52), loop('trophy', 78, 28, 38, { on: 'great' })],
  // What a position is worth
  'It keeps a number for each kind of piece.': ['pawn', 'knight', 'bishop', 'rook', 'queen'].flatMap((n, i) => [piece(n, 12 + 19 * i, 22, 24, { on: 0.2 + 0.12 * i }), text(['1', '3', '3', '5', '9'][i], 12 + 19 * i, 46, { id: `n${i}`, size: 7.5, tone: 'orange', on: 0.25 + 0.12 * i })]),
  'Add up your own, take away those of the other side, and you know who stands better.': [piece('queen', 14, 20, 24), piece('pawn', 28, 24, 18), text('10', 21, 46, { size: 8, tone: 'green', on: 'own' }), text('−', 42, 46, { size: 8, on: 'take' }), dark('rook', 58, 21, 22, { on: 'other' }), dark('knight', 72, 21, 22, { on: 'other' }), text('8', 65, 46, { size: 8, tone: 'red', on: 'side' }), chip('+2', 90, 34, { tone: 'green', size: 6, on: 'better' })],
  'At first all the numbers are nought.': ['pawn', 'knight', 'bishop', 'rook', 'queen'].flatMap((n, i) => [piece(n, 12 + 19 * i, 22, 24), text('0', 12 + 19 * i, 46, { id: `n${i}`, size: 7.5, tone: 'grey', on: 'nought' })]),
  'It has no idea that a queen is strong.': [piece('queen', 34, 28, 44), text('0', 62, 28, { size: 12, tone: 'grey' }), pico('think', 84, 32, 28, { on: 'idea' })],
  // From worth to chance
  'The sum is squeezed into a chance to win, between nought and one.': [chip('+2', 14, 28, { tone: 'green', size: 7 }), model('funnel', 38, 28, 24, { on: 'squeezed' }), bar(76, 26, 40, 9, { tone: 'green', on: 'chance', from: { v: 0.7 } }), text('0', 56, 38, { on: 'nought' }), text('1', 96, 38, { on: 'one' })],
  'After the game it compares.': [bar(28, 26, 40, 9, { tone: 'orange', from: { v: 0.3 } }), text('its guess', 28, 14, { size: 4.4 }), model('scales', 72, 30, 42, { on: 'compares' })],
  'If it gave itself a chance of thirty percent and won, the numbers were too low for what it had.': [bar(50, 14, 70, 9, { tone: 'orange', on: 'chance', from: { v: 0.3 } }), text('30%', 26, 26, { size: 5, on: 'thirty' }), bar(50, 38, 70, 9, { id: 'truth', tone: 'green', on: 'won' }), text('won', 78, 50, { size: 5, on: 'won' }), chip('too low', 30, 52, { tone: 'red', on: 'low' })],
  'So they go up a little.': ['knight', 'rook', 'queen'].flatMap((n, i) => [piece(n, 22 + 28 * i, 22, 26), text(['2.8', '4.7', '8.6'][i], 22 + 28 * i, 46, { id: `u${i}`, size: 7, tone: 'green', go: [['up', { text: ['3.0', '4.9', '8.8'][i], y: 44 }]] })]),
  // Playing against itself
  'It needs hundreds of games, and no teacher has that much time.': [loop('chess', 26, 28, 42), text('× 100s', 26, 54, { size: 5, on: 'hundreds' }), model('writer', 66, 30, 34, { on: 'teacher' }), model('clock', 88, 20, 20, { on: 'time' })],
  'So it plays both sides.': [loop('chess', 50, 34, 38), loop('machine', 13, 28, 23, { on: 'both' }), loop('machine', 87, 28, 23, { id: 'm2', on: 'sides' })],
  'The opponent is always as strong as it is, never too easy and never hopeless, and grows with it.': [bar(34, 28, 14, 42, { id: 'me', up: true, tone: 'teal', from: { v: 0.25 }, go: [['easy', { v: 0.45 }], ['grows', { v: 0.85 }]] }), bar(66, 28, 14, 42, { id: 'you', up: true, tone: 'orange', from: { v: 0.25 }, go: [['easy', { v: 0.45 }], ['grows', { v: 0.85 }]] }), piece('king', 14, 28, 22), dark('king', 86, 28, 22), text('=', 50, 28, { size: 9, on: 'strong' })],
  'This is called self play.': [loop('machine', 15, 24, 25), loop('machine', 85, 24, 25, { id: 'm2' }), model('round_again', 50, 24, 26, { go: [['self', { r: 180 }]] }), chip('self play', 50, 51, { tone: 'purple', size: 6.5, on: 'self', how: 'up' })],
  // Learning from memory
  'One game is a poor teacher.': [loop('chess', 32, 30, 48), chip('1', 70, 22, { tone: 'grey', size: 10, on: 'one' }), model('sad', 84, 42, 18, { on: 'poor' })],
  'Perhaps it won by luck.': [piece('king', 28, 28, 38), loop('nextword', 70, 28, 38, { on: 'luck' })],
  'So it keeps positions from many games, and after each game it looks at a few hundred of them again, old and new, mixed up.': [model('shelf', 26, 28, 40, { on: 'keeps' }), model('glass', 30, 28, 20, { on: 'looks' }), ...['blue', 'orange', 'purple', 'teal', 'pink', 'green'].map((t, i) => panel(62 + 14 * (i % 3), 18 + 20 * Math.floor(i / 3), 11, 15, { id: `cd${i}`, tone: t, on: 'hundred', from: { r: 0 }, go: [['mixed', { r: [12, -15, 8, -10, 16, -8][i] }]] }))],
  'This is called experience replay.': [model('shelf', 26, 24, 34), model('round_again', 72, 24, 30, { go: [['experience', { r: 180 }]] }), chip('experience replay', 50, 52, { tone: 'purple', size: 5.6, on: 'experience', how: 'up' })],
  // Thinking ahead
  'Numbers alone are not enough.': [text('9  5  3  3  1', 36, 28, { size: 8, tone: 'orange' }), model('cross', 82, 28, 24, { on: 'not' })],
  'If you take a pawn and lose your queen on the next move, the count was right and the move was bad.': [dark('pawn', 34, 32, 24, { off: 'lose' }), piece('queen', 12, 26, 32, { go: [['take', { x: 34 }], ['next', { o: 0.2 }]] }), dark('bishop', 62, 26, 30, { on: 'lose', go: [['next', { x: 46 }]] }), chip('+1', 82, 14, { tone: 'green', size: 6, on: 'count' }), chip('−9', 82, 40, { tone: 'red', size: 8, on: 'bad' })],
  'So before it judges, it lets all the captures play out in its head.': [pico('think', 18, 34, 32), piece('queen', 44, 26, 24, { on: 'captures' }), arrow(56, 26, 7, { tone: 'orange', on: 'captures' }), dark('pawn', 67, 29, 18, { on: 'captures' }), arrow(77, 26, 7, { id: 'a2', turn: 180, tone: 'red', on: 'play' }), dark('bishop', 89, 26, 24, { on: 'play' }), chip('then judge', 66, 50, { tone: 'green', on: 'head' })],
  // From here to the champions
  'In twenty seventeen a program called AlphaZero learned chess in the same way, by playing itself, knowing only the rules.': [chip('2017', 16, 10, { tone: 'navy', size: 5.6, on: 'seventeen' }), model('laptop', 24, 34, 32, { on: 'program' }), text('AlphaZero', 24, 54, { size: 4.6, on: 'AlphaZero' }), loop('chess', 58, 30, 32, { on: 'chess' }), model('rules', 88, 28, 24, { on: 'rules' })],
  'It used a deep network instead of a few numbers, and thousands of special chips.': [model('layers', 28, 28, 38, { on: 'deep' }), ...[58, 73, 88].map((x, i) => model('server', x, 28, 26, { id: `sv${i}`, on: ['thousands', 'special', 'chips'][i] }))],
  'Within hours it was stronger than any person.': [model('clock', 16, 26, 24, { on: 'hours' }), bar(50, 27, 13, 40, { id: 'prog', up: true, tone: 'green', on: 'stronger' }), bar(74, 27, 13, 40, { id: 'human', up: true, tone: 'orange', on: 'person', from: { v: 0.7 } }), text('program', 50, 52, { size: 4 }), text('person', 74, 52, { size: 4, on: 'person' })],

  // ---- gan: Making, not judging
  'So far every network looked at something and gave an answer.': [model('photo_cat', 16, 28, 26), loop('machine', 50, 30, 36), chip('cat', 86, 28, { tone: 'green', size: 7, on: 'answer' })],
  'This one makes something new.': [loop('machine', 34, 30, 42), model('photo_cat_grey', 80, 28, 30, { on: 'new', how: 'fade' })],
  'Give it random numbers and it turns them into a dot, a face, or a voice.': [loop('nextword', 13, 28, 24, { on: 'random' }), loop('machine', 44, 30, 32), dot(78, 9, 'blue', { size: 8, on: 'dot' }), model('happy', 78, 28, 17, { on: 'face' }), model('speaker', 78, 49, 17, { on: 'voice' })],
  'Such networks are called generative.': [loop('machine', 38, 26, 40), model('happy', 76, 16, 16), model('speaker', 88, 34, 17), chip('generative', 50, 53, { tone: 'purple', size: 6.5, on: 'generative', how: 'up' })],
  // Two rivals
  'How do you teach a network to make something good, when nobody can say exactly what good means?': [pico('think', 26, 32, 38), loop('machine', 72, 34, 32), model('question', 50, 14, 20, { on: 'nobody' })],
  'Let a second network be the judge.': [loop('machine', 24, 30, 34), loop('networks', 74, 30, 38, { on: 'second' }), chip('judge', 74, 54, { tone: 'navy', on: 'judge' })],
  'One forges, the other hunts for forgeries.': [model('forger', 28, 28, 42, { how: 'left', on: 0 }), model('detective', 74, 28, 42, { on: 'other', how: 'right' }), model('coin', 51, 34, 15, { on: 'forges' }), chip('fake?', 51, 52, { tone: 'red', on: 'forgeries' })],
  // Taking turns
  'First the detective studies real dots and fakes, and learns to tell them apart.': [model('detective', 82, 28, 38), ...[[14, 14], [24, 24], [12, 30], [26, 38]].map(([x, y], i) => dot(x, y, 'blue', { id: `re${i}`, size: 6, on: 'real' })), ...[[42, 16], [52, 28], [40, 36], [54, 42]].map(([x, y], i) => dot(x, y, 'orange', { id: `fa${i}`, size: 6, on: 'fakes' })), line(33, 28, 44, { turn: 90, tone: 'navy', on: 'apart', how: 'fade' })],
  'Then the forger changes its weights so that its fakes look more real to the detective.': [model('forger', 15, 28, 34), model('detective', 84, 28, 34), model('knob', 37, 16, 15, { on: 'weights', go: [['weights', { r: 70 }]] }), ...[[54, 14], [62, 24], [52, 34], [64, 44]].map(([x, y], i) => dot(x - 12, y + 8, 'orange', { id: `fa${i}`, size: 6, go: [['real', { x, y }]] })), ...[[58, 16], [66, 30], [56, 40]].map(([x, y], i) => dot(x, y, 'blue', { id: `re${i}`, size: 6 }))],
  'Round after round, both improve.': [model('forger', 14, 28, 32), model('detective', 84, 28, 32), bar(37, 28, 11, 36, { id: 'f', up: true, tone: 'purple', from: { v: 0.3 }, go: [['after', { v: 0.55 }], ['improve', { v: 0.9 }]] }), bar(63, 28, 11, 36, { id: 'd', up: true, tone: 'orange', from: { v: 0.3 }, go: [['round#2', { v: 0.6 }], ['improve', { v: 0.92 }]] })],
  // Learning through the rival
  'The forger never sees a real dot.': [model('forger', 26, 28, 42), model('shades', 64, 28, 32, { on: 'never', how: 'down' }), dot(86, 20, 'blue', { size: 7 }), dot(90, 34, 'blue', { id: 'r2', size: 7 })],
  'It only learns which way to push each fake so that the detective trusts it more.': [model('forger', 14, 28, 32), model('detective', 84, 28, 34), dot(38, 38, 'orange', { size: 8, go: [['push', { x: 50, y: 28 }], ['trusts', { x: 60, y: 20 }]] }), arrow(46, 46, 20, { turn: -35, tone: 'green', on: 'way' }), model('check', 64, 44, 13, { on: 'more' })],
  'The blame passes backwards through the detective and into the forger.': [model('forger', 18, 28, 36), model('detective', 62, 28, 36), chip('caught', 88, 14, { tone: 'red', on: 0 }), arrow(82, 28, 12, { turn: 180, tone: 'red', on: 'backwards', how: 'right' }), arrow(40, 28, 13, { id: 'a2', turn: 180, tone: 'red', on: 'into', how: 'right' })],
  // Copying only a part
  'A lazy forger who finds one trick that works may use it again and again.': [model('forger', 20, 28, 38), ...[0, 1, 2, 3].map((i) => model('coin', 48 + 14 * i, 28, 15, { id: `same${i}`, on: ['trick', 'use', 'again', 'again#2'][i] }))],
  'If it copies just one of four clouds, every fake looks fine, yet three clouds are missing.': [...real(), ...cloud('orange', [[20, 17], [27, 12], [23, 10], [30, 18]], 'fk', { size: 4, on: 'one' }), ...CLOUDS.slice(1).map(([x, y], i) => text('?', x, y, { id: `ms${i}`, size: 12, tone: 'red', on: 'missing' })), model('check', 50, 14, 13, { on: 'fine' })],
  'This is called mode collapse.': [...real(), ...cloud('orange', [[20, 17], [27, 12], [23, 10], [30, 18]], 'fk', { size: 4 }), chip('mode collapse', 50, 30, { tone: 'purple', size: 6, on: 'mode' })],
  // It never settles
  'In other lessons the error goes down and stays down.': [...[1, 0.6, 0.35, 0.2, 0.15, 0.13].map((v, i) => bar(14 + 14.4 * i, 30, 9, 42, { id: `er${i}`, up: true, tone: 'teal', on: 0.1 + 0.14 * i, from: { v } }))],
  'Here each side makes the task harder for the other, so scores go up and down for ever.': [...[0.4, 0.8, 0.3, 0.9, 0.35, 0.75].map((v, i) => bar(14 + 14.4 * i, 30, 9, 42, { id: `er${i}`, up: true, tone: 'orange', from: { v: 0.5 }, go: [[['side', 'harder', 'scores', 'up', 'down', 'ever'][i], { v }]] }))],
  'A good moment can be followed by a bad one.': [model('happy', 30, 28, 34, { on: 'good' }), arrow(52, 28, 9, { tone: 'grey', on: 'followed' }), model('sad', 74, 28, 34, { on: 'bad' })],
  // What it is used for
  'Networks like these have made faces of people who do not exist, and turned sketches into photos.': [model('child', 14, 28, 26, { on: 'faces' }), model('writer', 32, 28, 28, { on: 'people' }), text('?', 24, 51, { size: 6, on: 'exist' }), grid(['0100010', '0110110', '0111110', '0101010', '0111110', '0011100'], 60, 28, 18, { on: 'sketches' }), arrow(73, 28, 7, { tone: 'orange', on: 'into' }), model('photo_cat', 88, 28, 20, { on: 'photos' })],
  'That is useful and fun, and it is also why you should not trust every picture you see.': [model('photo_dog', 30, 28, 34), model('eye', 66, 18, 22, { on: 'see' }), model('question', 30, 28, 24, { on: 'trust' }), model('glass', 78, 40, 22, { on: 'not' })],
};
