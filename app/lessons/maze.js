const { MAZES, Maze } = require('../core/maze');
const { between, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'maze', name: 'Maze', level: 4, kind: 'Q-learning',
  about: 'No map and no hints, only a reward at the end. Watch the good news spread backwards from the goal.',
  steps: 100, stepName: 'attempt', speed: 1, go: 'Start exploring',
  create: (settings, seed) => new Maze(settings, seed),
  defaults: { maze: 'rooms', curiosity: 0.1, rate: 0.5, patience: 0.9, slip: 0 },
  settings: [
    { key: 'maze', name: 'Choose the maze', short: 'Maze', options: MAZES },
    { key: 'curiosity', name: 'Curiosity (exploration)', short: 'Curiosity', values: [0, 0.05, 0.1, 0.3, 0.6, 1], show: percent, help: 'How often it tries a random way instead of the best one it knows.' },
    { key: 'rate', name: 'Learning rate', values: [0.03, 0.1, 0.3, 0.5, 1], help: 'How much one experience changes its notes. At 1 it believes only the latest one.' },
    { key: 'patience', name: 'Patience (discount)', short: 'Patience', values: [0.5, 0.8, 0.9, 0.95, 0.99], show: percent, help: 'How much a reward is still worth one move earlier. Low patience cares only about what is close.' },
    { key: 'slip', name: 'Slippery floor', values: [0, 0.1, 0.3], show: percent, help: 'How often a move goes a random way, whatever it wanted. Try this in the maze with pits.' },
  ],
  measures: [
    { key: 'extra', name: 'Extra moves in its best route', main: true, better: 'low', format: (v) => (v >= 1 ? 'no route yet' : v === 0 ? 'none' : `${percent(v)} longer`), share: (v) => v, about: 'Its notes are followed without exploring, and the length compared with the shortest safe route. None is perfect.' },
    { key: 'arrived', name: 'Attempts that reached the goal', better: 'high', format: percent, share: (v) => v, about: 'Out of the last 20. With curiosity switched on it sometimes strays, or steps into a pit, even when it knows better.' },
    { key: 'explored', name: 'Squares it knows something about', better: 'high', format: percent, share: (v) => v, about: 'The share of free squares it has stood on at least once and written a note about.' },
  ],
  status(sim) {
    if (!sim.steps) return 'It stands at the start and knows nothing: not where the goal is, not even that there are walls.';
    const n = sim.path.length - 1, { moves } = sim.follow();
    const last = sim.how === 'goal' ? `Reached the goal in ${n} moves.` : sim.how === 'pit' ? `Fell into a pit after ${n} moves.` : 'Gave up after 200 moves.';
    return `Attempt ${sim.steps}: ${last.toLowerCase().replace(/\.$/, '')}. ${moves === null ? 'Its notes do not lead to the goal yet.' : `Its notes give a route of ${moves}${moves === sim.shortest ? ', the shortest there is' : ` (shortest: ${sim.shortest})`}.`}`;
  },
  watch: 'Green squares are places it believes are good. The stronger the green, the better. Red is bad. The arrow is the way it likes best from there, and the orange dots are its last attempt. At first only the square beside the goal turns green. Each attempt carries the news one step further back.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Not started yet', good: true, text: 'Press Start exploring, then come back.' };
    if (now.extra === 0) return { name: 'Solved', good: true, text: now.arrived < 0.8 ? 'Its notes hold the shortest safe route. It still misses the goal at times, because curiosity or a slippery floor sends it off the route.' : 'Its notes hold the shortest safe route.' };
    if (now.extra < 1) return { name: s.slip > 0 ? 'A careful route' : 'Good, not the best', good: true, text: s.slip > 0 ? 'It goes a longer way round on purpose. On a slippery floor the shortest way is too risky, so this may well be the wise choice.' : 'It has a route, but a shorter one exists. It keeps using what works, so it seldom tries the other way. More curiosity, or more attempts, may find it.' };
    return { name: 'Still searching', good: false, text: sim.steps < 40 ? 'The news from the goal has not reached the start yet. Let it go on.' : 'After this many attempts its notes should lead somewhere. Try a higher learning rate, or less curiosity.' };
  },
  ideas: [
    { term: 'Learning from reward', say: 'Nobody shows it the way. It moves, and sometimes something good or bad happens. The goal is worth one point, a pit costs one, and every move costs a tiny bit. That is all it is ever told.', picture: { kind: 'flow', boxes: ['look', 'move', 'reward', 'learn'], note: 'again and again' }, see: 'Watch: the first attempts wander about.' },
    { term: 'Four notes for every square', say: 'For each square it keeps four numbers, one for each way it could go. Each number is a guess of how well things will turn out if it goes that way. These guesses are called Q values.', picture: { kind: 'bars', labels: ['up', 'right', 'down', 'left'], from: [0.3, 0.3, 0.3, 0.3], to: [0.2, 0.8, 0.35, 0.1], note: 'its notes for one square' }, see: 'Watch: the arrow shows the best of the four.' },
    { term: 'News travels backwards', say: 'The square beside the goal learns first, because the reward is right there. Next time, the square before it learns that it leads to a good square. So the good news spreads back to the start, step by step.', picture: { kind: 'flow', boxes: ['start', 'square', 'square', 'goal'], backwards: true, note: 'from the goal back to the start' }, see: 'Watch: use One step and follow the green.' },
    { term: 'Patience', say: 'A reward far away is worth less than one close by. Each move back, the value shrinks a little. So of two routes to the same goal, the shorter one looks better. The shrinking is called the discount.', picture: { kind: 'bars', labels: ['beside the goal', '5 moves away', '10 moves away', '20 moves away'], from: [0, 0, 0, 0], to: [1, 0.59, 0.35, 0.12], note: 'worth of the goal with patience 90 percent' }, see: 'Design: compare patience 50 and 95 percent.' },
    { term: 'Explore or exploit', say: 'Should it take the best way it knows, or try something new? Always taking the best way may miss a shorter one. Always trying something new never makes use of what it knows. It needs a bit of both.', picture: { kind: 'flow', boxes: ['best', 'best', 'random', 'best'], note: 'mostly the best, sometimes a surprise' }, see: 'Design: set curiosity to 100 percent.' },
    { term: 'Playing safe', say: 'If the floor is slippery, the shortest way along the pits is a bad idea. The learner finds that out for itself. It falls in a few times, and then prefers the longer way round.', picture: { kind: 'bars', labels: ['short way by the pits', 'longer way round'], from: [0.5, 0.5], to: [0.2, 0.8], note: 'how good each looks on a slippery floor' }, see: 'Design: choose Short but risky and make the floor slippery.' },
  ],
  notes: [
    { question: 'Why keep a table and not use a network?', text: ['There are 64 squares and 4 ways to go, so 256 numbers hold everything there is to know. A table that small fills up quickly and is never confused.', 'The Tower of Hanoi lesson shows the other case, where the positions are too many for a table and a network has to find the rule.'],
      decision: 'A table. Use a network when there are too many situations to list.' },
    { question: 'How curious should it be?', text: ['The usual advice is to explore a little. Here, surprisingly, it learns the two rooms just as well with none. The reason is the small cost of each move: a way it has tried looks slightly bad, so one it has not tried looks better, and it explores anyway.', 'What does matter is too much curiosity. Share of the last 20 attempts that reached the goal, after 100 attempts, middle of 20 runs:'],
      bar: 'attempts that reached the goal', rows: [['0%', '100%', 1, false], ['10%', '100%', 1, true], ['60%', '100%, but by long detours', 1, false], ['100%', '25%', 0.25, false]],
      decision: '10%. It costs little, and it protects against settling too early.', tryIt: [['Try 100%', { curiosity: 1 }], ['Try 0%', { curiosity: 0 }]] },
    { question: 'How patient must it be?', text: ['On the winding path the goal is 35 moves away. With patience at 50%, the value of the goal halves with every move, and next to nothing of it is left at the start. Runs that found the shortest route after 60 attempts, middle of 20 runs:'],
      bar: 'middle run found the route', rows: [['50%', 'no route yet in any run', 'failed', false], ['80%', 'found it in most runs', 1, false], ['90%', 'found it in every run', 1, true], ['99%', 'found it in every run', 1, false]],
      decision: '90%. The further away the reward, the more patience it takes.', tryIt: [['Winding, 50%', { maze: 'winding', patience: 0.5 }], ['Winding, 90%', { maze: 'winding' }]] },
    { question: 'Is the shortest way always the best?', text: ['In the maze with pits the shortest route has 7 moves and runs right beside them. On a firm floor it learns that route. Then the floor was made slippery. Length of its favourite route after 400 attempts, middle of 20 runs:'],
      bar: 'extra moves it accepts', rows: [['Firm floor', '7 moves, the shortest', 0, false], ['10% slippery', '11 moves, a detour away from the pits', 0.571, false], ['30% slippery', '11 moves, and in some runs no steady route', 0.571, false]],
      decision: 'Nobody told it to be careful. The falls were in the reward, and the detour follows from them.', tryIt: [['Pits, firm floor', { maze: 'pits' }], ['Pits, slippery floor', { maze: 'pits', slip: 0.1 }]] },
    { question: 'Which learning rate?', text: ['Nothing is left to luck in this maze on a firm floor, so one experience can be believed fully. After 100 attempts, 0.03 had no route in any of 20 runs. Every rate from 0.1 to 1 had one.'],
      decision: '0.5. It is quick, and it still averages a little when the floor is slippery.', tryIt: [['Try 0.03', { rate: 0.03 }]] },
  ],
  quiz: [
    q('Learning from reward', 'What is the learner told while it moves?', 'Only the reward or cost of what just happened', 'It has to work out for itself which moves led there.', ['The shortest route', 'Then there would be nothing left to learn.'], ['Whether each move was the best one', 'That would be learning from right answers, not from reward.']),
    q('Four notes for every square', 'What does a Q value stand for?', 'A guess of how well things will turn out after going that way from that square', 'It counts everything that follows, not only the next move.', ['The number of times it has been there', 'It does not count visits. It guesses the outcome.'], ['The distance to the nearest wall', 'It knows nothing about walls, except that bumping into one costs a little.']),
    q('News travels backwards', 'After the first success, which square has learned the most about the goal?', 'The one right beside it', 'The reward was one move away. Squares further back learn it later, from their neighbours.', ['The start', 'The start is the last to hear, because it is the furthest away.'], ['All squares equally', 'Only squares whose next step was already known to be good learn something.']),
    (r) => { const p = [90, 80, 50][between(r, 0, 2)], v = (p / 100) ** 2; return q('Patience', `Patience is ${p}%. The goal is worth 100 points. What is it worth two moves earlier, leaving out the cost of moving?`, `${Math.round(v * 100)} points`, `It shrinks to ${p}% twice: 100, then ${p}, then ${Math.round(v * 100)}.`, [`${p} points`, 'That is one move earlier. It shrinks once more.'], [`${p === 50 ? 0 : 200 - 100 - 2 * (100 - p)} points`, 'That takes away the same amount twice. Each time it is a share of what is left.']); },
    q('Explore or exploit', 'Curiosity is at 100%. What happens?', 'It moves at random for ever, though its notes do get better', 'It learns about the maze but never acts on it.', ['It finds the goal fastest', 'Random walking reaches the goal only by accident.'], ['It never writes any notes', 'It writes them all the same. It only ignores them when moving.']),
    q('Explore or exploit', 'It has found a route and always follows it. What can go wrong?', 'It may never notice that a shorter route exists', 'Without trying something else now and then, it cannot find out.', ['It forgets the route', 'Its notes stay. Following the route even confirms them.'], ['The route gets longer', 'The maze does not change.']),
    q('Playing safe', 'The floor is slippery and the shortest way runs along pits. Why does it take the longer way?', 'Because falling in now and then costs more than a few extra moves', 'Its notes hold the average outcome, falls included.', ['Because it cannot see the short way', 'It has tried it. That is how it learned that it is risky.'], ['Because longer routes earn more', 'Every extra move costs a little. It pays that price to be safe.']),
    q('Four notes for every square', 'Why would this method struggle with chess?', 'There are far too many positions to keep notes for each', 'That is why a network is used instead of a table when the problem is big.', ['Chess has no reward', 'Winning and losing are rewards.'], ['Chess has more than four moves', 'It could keep more numbers for each position. The trouble is how many positions there are.']),
  ],
};
