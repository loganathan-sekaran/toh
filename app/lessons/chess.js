const { ChessLearner, MODELS } = require('../core/chess-learner');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
const NAMES = ['pawn', 'knight', 'bishop', 'rook', 'queen'];
module.exports = {
  key: 'chess', name: 'Chess', level: 4, place: 3, kind: 'Self-play',
  about: 'It knows the rules and nothing else. Watch it play against itself, find out what a queen is worth, and then play against it.',
  steps: 100, stepName: 'game', speed: 1, go: 'Let it play itself', test: true, testName: 'Play', markEvery: 5,
  create: (settings, seed) => new ChessLearner(settings, seed),
  defaults: { model: 'pieces', curiosity: 0.3, rate: 0.003 },
  settings: [
    { key: 'model', name: 'Choose what it can learn', short: 'Model', options: MODELS },
    { key: 'curiosity', name: 'Curiosity (exploration)', short: 'Curiosity', values: [0, 0.05, 0.1, 0.3, 0.6, 1], show: percent, help: 'How often it makes a random move instead of the one it thinks best.' },
    { key: 'rate', name: 'Learning rate', values: [0.0003, 0.001, 0.003, 0.01, 0.03], help: 'How far each remembered position moves its numbers. Large steps make them jump about.' },
  ],
  measures: [
    { key: 'exam', name: 'Points against a random player', main: true, better: 'high', format: percent, share: (v) => v, about: 'Every fifth game is an exam against a player that moves at random. A win is a full point, a draw is half. The last 20 exams count. 50% is no better than random.' },
    { key: 'order', name: 'Pieces in the right order', better: 'high', format: percent, share: (v) => v, about: 'Chess books say a queen is worth more than a rook, a rook more than a bishop or a knight, and all of them more than a pawn. This is the share of such pairs it has the right way round. Nobody told it.' },
    { key: 'decided', name: 'Practice games that end in checkmate', better: 'high', format: percent, share: (v) => v, about: 'Out of the last 40 games against itself. The others were drawn, or stopped after 80 moves by each side. Two players of equal strength often draw, so this need not reach 100%.' },
  ],
  status(sim) {
    if (!sim.steps) return 'It knows the rules, but not what is good. Every piece is worth nothing to it, so it moves at random.';
    const v = sim.pieces(), top = v.indexOf(Math.max(...v)), how = sim.how ? sim.how.how : 'stopped, too long';
    return `Game ${sim.steps}${sim.exam === null ? '' : ', an exam'}: ${how}. It now thinks the ${NAMES[top]} is worth the most${v[top] <= 0 ? ', though nothing is worth much' : ''}.`;
  },
  watch: 'Each step is a whole game. Above is how the last one ended. It plays both sides, and after the game it asks which side won, and turns its numbers so that they would have told it. It is never told that a queen is strong, or that losing pieces is bad.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not started yet', good: true, text: 'Press "Let it play itself", then come back.' };
    if (sim.exams.length < 8) return { name: 'Too early to say', good: true, text: 'It has sat only a few exams. Let it play on.' };
    if (now.exam >= 0.9) return { name: 'It beats random play', good: true, text: `It wins nearly every exam${now.order < 1 ? ', though not all its pieces are in the order of the books yet' : ', and its pieces are in the order of the books'}. Against people it is still a beginner. Try it under Play.` };
    if (now.exam > 0.65) return { name: 'Getting there', good: true, text: 'It wins more than it loses. Let it play another hundred games.' };
    return { name: 'Still lost', good: false, text: sim.steps < 60 ? 'It has seen too few games that were won or lost. Let it go on.' : 'After so many games it should do better. Check the learning rate and the curiosity in Design, or give the big model more time.' };
  },
  ideas: [
    { term: 'Only the result counts', say: 'In the maze there was a reward at the goal. In chess it comes at the very end, after perhaps a hundred moves. You won, or you lost. Which move was the good one? Nobody says. That makes chess one of the great tests for learning by reward.', picture: { kind: 'flow', boxes: ['move', 'move', 'move', 'move', 'won!'], note: 'one word at the end of it all' }, see: 'Watch: it learns only after a game is over.' },
    { term: 'What a position is worth', say: 'It keeps a number for each kind of piece. Add up your own, take away those of the other side, and you know who stands better. At first all the numbers are nought. It has no idea that a queen is strong.', picture: { kind: 'bars', labels: ['pawn', 'knight', 'bishop', 'rook', 'queen'], from: [0, 0, 0, 0, 0], to: [0.11, 0.33, 0.33, 0.55, 1], note: 'found out, not told' }, see: 'Watch: the five bars below the speed.' },
    { term: 'From worth to chance', say: 'The sum is squeezed into a chance to win, between nought and one. After the game it compares. If it gave itself a chance of thirty percent and won, the numbers were too low for what it had. So they go up a little.', picture: { kind: 'bars', labels: ['it thought', 'it was'], from: [0.3, 1], to: [0.45, 1], note: 'a little closer each time' }, see: 'Play: it tells you what it thinks of its chances.' },
    { term: 'Playing against itself', say: 'It needs hundreds of games, and no teacher has that much time. So it plays both sides. The opponent is always as strong as it is, never too easy and never hopeless, and grows with it. This is called self play.', picture: { kind: 'flow', boxes: ['play', 'result', 'learn', 'play'], note: 'a rival who is always your equal' }, see: 'Watch: each step is one game against itself.' },
    { term: 'Learning from memory', say: 'One game is a poor teacher. Perhaps it won by luck. So it keeps positions from many games, and after each game it looks at a few hundred of them again, old and new, mixed up. This is called experience replay.', picture: { kind: 'cards', count: 15, note: 'old games, looked at again' }, see: 'Design: why it does not learn from the last game alone.' },
    { term: 'Thinking ahead', say: 'Numbers alone are not enough. If you take a pawn and lose your queen on the next move, the count was right and the move was bad. So before it judges, it lets all the captures play out in its head.', picture: { kind: 'flow', boxes: ['take', 'take back', 'take', 'quiet', 'count'], note: 'count when it is quiet' }, see: 'Play: the strongest level also looks at the answers to its moves.' },
    { term: 'From here to the champions', say: 'In twenty seventeen a program called AlphaZero learned chess in the same way, by playing itself, knowing only the rules. It used a deep network instead of a few numbers, and thousands of special chips. Within hours it was stronger than any person.', picture: { kind: 'bars', labels: ['this one', 'a good club player', 'AlphaZero'], from: [0, 0, 0], to: [0.12, 0.5, 1], note: 'a rough picture, not measured' }, see: 'Play: the levels were trained for longer, before the app was made.' },
  ],
  notes: [
    { question: 'How little can it know and still learn?', text: ['The simplest useful thing is one number for each kind of piece: five numbers. The other choice here is a number for every kind on every square, 384 of them. That can say that a knight belongs in the middle, but there is far more to find out.', 'To compare, each played 20 games against a player with the numbers from chess books, 1, 3, 3, 5 and 9, who looks ahead just as far. Half of the points means equally good. After 100 practice games, middle of 7 runs:'],
      bar: 'points against the player from the books', rows: [['Five numbers', '35% of the points', 0.35, true], ['384 numbers', '13% of the points', 0.13, false]],
      decision: 'Five numbers for learning in front of your eyes. The players you can choose under Play have 384, because they had 40,000 games to learn them.', tryIt: [['Try 384 numbers', { model: 'places' }]] },
    { question: 'How curious should it be?', text: ['Without any random moves, its games against itself look much alike, and it learns little from them. With only random moves, it never sees what good play leads to. Points against the player from the books after 100 games, middle of 7 runs:'],
      bar: 'points against the player from the books', rows: [['0%', '7%', 0.07, false], ['10%', '15%', 0.15, false], ['30%', '35%', 0.35, true], ['60%', '23%', 0.23, false], ['100%', '7%', 0.07, false]],
      decision: '30%, far more than in the maze. A chess position can go on in so many ways that it pays to look around.', tryIt: [['Try 0%', { curiosity: 0 }], ['Try 100%', { curiosity: 1 }]] },
    { question: 'Why does it look at old games again?', text: ['The simplest way is to learn from the last game and forget it. But whatever happened in that one game then pulls all the numbers its way. So it keeps up to 24,000 positions, and after each game it looks at 400 of them, drawn by lot. Points after 100 games, middle of 7 runs:'],
      bar: 'points against the player from the books', rows: [['Only the newest 6 positions', '15%', 0.15, false], ['Positions from all games', '35%', 0.35, true]],
      decision: 'Keep the old games. It costs some memory and makes every game count many times.' },
    { question: 'How big should each correction be?', text: ['Points against the player from the books after 100 games, middle of 7 runs. The runs differ a lot from each other, so small differences here mean nothing:'],
      bar: 'points against the player from the books', rows: [['0.0003', '15%', 0.15, false], ['0.001', '35%', 0.35, false], ['0.003', '35%', 0.35, true], ['0.01', '15%', 0.15, false], ['0.03', '28%', 0.28, false]],
      decision: '0.003. Smaller ones have not got far enough after 100 games, and larger ones jump about.', tryIt: [['Try 0.0003', { rate: 0.0003 }]] },
    { question: 'How far does it get?', text: ['With five numbers and 400 games it is about as good as the player from the books. It has found out for itself what people learned over centuries, but it does not get beyond that, because five numbers cannot say more.', 'The players under Play were trained on a computer before the app was made, by the same method. Points against the player from the books, 60 games each:'],
      bar: 'points against the player from the books', rows: [['Five numbers, 400 games', '45%', 0.45, false], ['384 numbers, 1,000 games', '9%', 0.09, false], ['384 numbers, 5,000 games', '23%', 0.23, false], ['384 numbers, 40,000 games', '62%', 0.62, true]],
      decision: 'The bigger model needs a hundred times as many games, and then goes further. Against a good human player it would still lose, because it hardly looks ahead.' },
  ],
  quiz: [
    q('Only the result counts', 'What makes learning chess harder than learning the maze?', 'The reward comes only at the end of a long game', 'It has to work out for itself which of many moves mattered.', ['The rules are secret', 'It knows the rules from the start.'], ['There is no reward at all', 'Winning and losing are the reward.']),
    q('What a position is worth', 'Before training every number is 0. How does it play?', 'At random', 'All positions look the same to it, so any move is as good as another.', ['It protects its queen', 'It does not know yet that a queen matters.'], ['It does not move', 'It has to move. It just has no reason to choose.']),
    (r) => { const p = between(r, 1, 3); return q('What a position is worth', `Take pawn 1, knight 3, rook 5, queen 9. You win a rook and lose a knight and ${p === 1 ? 'a pawn' : `${p} pawns`}. How do you stand?`, p < 2 ? 'One point better' : p === 2 ? 'Equal' : 'One point worse', `5 for the rook, take away 3 and ${p}: ${2 - p}.`, ['Five points better', 'You also lost something. Take it away.'], [`${3 + p + 5} points better`, 'What you lose is taken away, not added.']); },
    q('From worth to chance', 'It gave itself a chance of 20% and won. What happens to its numbers?', 'They move so that such a position counts as better', 'The result was better than it thought.', ['They stay, because it won', 'Winning does not mean the guess was right. It was far off.'], ['They are set back to 0', 'It changes them a little and keeps what it knows.']),
    q('Playing against itself', 'Why is playing against itself such a good way to practise?', 'The opponent is always about as strong as it is', 'Every game can go either way, so every game teaches something.', ['It always wins', 'One side wins and one side loses, and both are itself.'], ['It can cheat', 'Both sides follow the same rules.']),
    q('Learning from memory', 'Why does it look at old games again?', 'One game alone may have been luck', 'Mixed positions from many games give a steadier picture.', ['To remember its best moves by heart', 'It does not store moves. It adjusts its numbers.'], ['Because new games are not allowed', 'It plays a new game before every look back.']),
    q('Thinking ahead', 'It can take a pawn with its queen, and the queen will be taken back. What does it do?', 'It sees the queen being taken and looks for something else', 'It lets the captures play out before it counts.', ['It takes the pawn, a pawn is a pawn', 'It would lose far more on the next move.'], ['It gives up', 'There are other moves.']),
    q('From here to the champions', 'What did AlphaZero know about chess before it began?', 'Only the rules', 'It found out all the rest by playing itself.', ['Millions of games by masters', 'Earlier programs used those. AlphaZero did not.'], ['The value of each piece', 'It had to find that out, just like the one here.']),
  ],
};
