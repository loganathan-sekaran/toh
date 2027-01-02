const { Agent, TASKS } = require('../core/agent');
const { q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'agent', name: 'An agent with tools', level: 6, place: 3, kind: 'Agents',
  about: 'Give it a goal, a price list and a calculator. Then take things away, and watch how it fails.',
  steps: 80, stepName: 'turn', most: () => 0, speed: 0, go: 'Give it the goals',
  create: (settings, seed) => new Agent(settings, seed),
  defaults: { tools: 'both', memory: 2, limit: 6 },
  settings: [
    { key: 'tools', name: 'Its tools', short: 'Tools', options: {
      both: { name: 'Price list and calculator', about: 'Everything it needs.' },
      prices: { name: 'Price list only', about: 'It has to add up in its head, and slips on larger sums.' },
      calculator: { name: 'Calculator only', about: 'It has to guess the prices. The sum is then exact, and still wrong.' },
      none: { name: 'No tools', about: 'It guesses the prices and adds up in its head.' } } },
    { key: 'memory', name: 'Results it can keep in mind', short: 'Memory', values: [1, 2, 3], help: 'When a new result comes in and there is no room, the oldest is forgotten.' },
    { key: 'limit', name: 'Turns allowed for each goal', short: 'Turn limit', values: [3, 6, 10], help: 'After that it is stopped. Without a limit it could go round in circles for ever.' },
  ],
  measures: [
    { key: 'right', name: 'Goals reached', main: true, better: 'high', format: percent, share: (v) => v, about: `The share of its goals so far that ended with the right answer. There are ${TASKS.length} in all, and the later ones are harder.` },
    { key: 'wrong', name: 'Wrong answers given with confidence', better: 'low', format: percent, share: (v) => v, about: 'It finished and was wrong. That is worse than being stopped, because nobody notices.' },
    { key: 'moves', name: 'Turns for each goal', better: 'low', format: (v) => v.toFixed(1), share: (v) => Math.min(1, v / 10), about: 'Every turn costs time, and with a real model also money.' },
  ],
  status(sim) {
    if (!sim.trail.length) return 'It has a goal and has not started. Each turn is one round of think, act and look.';
    if (sim.over) return sim.over.answer === null ? `Stopped after ${sim.moves} turns without an answer. The right one was ${sim.over.truth}.` : `Its answer is ${sim.over.answer} coins. ${sim.over.right ? 'Right.' : `Wrong, it is ${sim.over.truth}.`}`;
    const t = sim.trail[sim.trail.length - 1];
    return `Turn ${sim.moves}. ${t.think} ${t.act}. Result: ${t.look}.`;
  },
  watch: 'Above is the goal, then its turns, one line each. The boxes show what it has in mind. It thinks about what is missing, uses one tool, notes the result, and starts again. In a real agent a language model does the thinking. Here it follows a few simple rules, so that you can see every turn.',
  diagnose(now, s, sim) {
    if (!sim.done.length) return { name: 'Working on the first goal', good: true, text: 'Let it finish a few goals, then come back.' };
    if (s.tools === 'calculator' || s.tools === 'none') return { name: 'Guessing the facts', good: false, text: 'Without the price list it invents prices, and calculates on with them. The way of working is right and the result is worthless.' };
    if (s.tools === 'prices') return { name: 'Slips in its sums', good: false, text: 'Small sums go well in its head, larger ones do not. A calculator costs one turn and is always right.' };
    if (now.right > 0.99) return { name: 'Reliable so far', good: true, text: 'It looks up what it needs, calculates with a tool, and stops when it is done.' };
    if (s.memory < 3 && s.limit > 3) return { name: 'Going round in circles', good: false, text: 'On goals with several things to buy, it forgets the first price while it looks up the next, and then looks it up again. Give it more memory.' };
    return { name: 'Stopped too early', good: false, text: 'It was on the right track and ran out of turns. A longer list of things to buy needs more of them.' };
  },
  ideas: [
    { term: 'From talking to doing', say: 'A chatbot answers. An agent does something. You give it a goal, such as find out what breakfast costs, and it decides for itself which steps to take, one after another.', picture: { kind: 'flow', boxes: ['goal', 'steps', 'result'], note: 'you give the goal, it finds the way' }, see: 'Watch: the goal stands at the top.' },
    { term: 'Think, act, look', say: 'It works in a loop. Think, what is still missing? Act, use one tool. Look, what came back? Then it thinks again. This goes on until nothing is missing.', picture: { kind: 'flow', boxes: ['think', 'act', 'look', 'think', 'act'], note: 'the loop of an agent' }, see: 'Watch: One step is one turn of the loop.' },
    { term: 'Tools', say: 'A language model is poor at sums and does not know the prices of today. So you give it tools, like a calculator, a price list, or a web search. It decides which tool to use, and when.', picture: { kind: 'cards', count: 6, note: 'choose the right tool' }, see: 'Design: take the calculator away.' },
    { term: 'Keeping things in mind', say: 'What it finds out must be kept somewhere. If its memory is too small, it forgets the first price while looking up the second. It looks up the first again, and forgets the second. Round and round.', picture: { kind: 'flow', boxes: ['apple 3', 'pear 4', 'apple?', 'pear?'], note: 'always one of them is gone' }, see: 'Design: set its memory to 1.' },
    { term: 'Knowing when to stop', say: 'An agent must stop when the goal is reached, and also when it is getting nowhere. So it is given a limit of turns. When the limit is reached, a person should take a look.', picture: { kind: 'bars', labels: ['turns used', 'turns allowed'], from: [0, 1], to: [1, 1], note: 'enough is enough' }, see: 'Design: change the number of turns allowed.' },
    { term: 'A small slip travels far', say: 'Say the bread costs three, and the agent notes thirty. Then everything after it is wrong too, however neat the sum. The more steps, the more chances for a slip. So check the results, above all before an agent buys or deletes something.', picture: { kind: 'bars', labels: ['1 step', '5 steps', '20 steps'], from: [1, 1, 1], to: [0.95, 0.77, 0.36], note: 'all steps right, if each is right 95 times in 100' }, see: 'Scores: wrong answers given with confidence.' },
  ],
  notes: [
    { question: 'How much must it keep in mind?', text: [`The ${TASKS.length} goals need up to three prices at once. With both tools and up to 6 turns for each goal:`],
      bar: 'goals reached', rows: [['1 result', '3 of 8, the rest in circles', 0.375, false], ['2 results', '6 of 8', 0.75, false], ['3 results', '8 of 8', 1, true]],
      decision: '3 would be right. The lesson starts with 2, so that the first goals go well and you see it stumble over breakfast.', tryIt: [['Memory 1', { memory: 1 }], ['Memory 3', { memory: 3 }]] },
    { question: 'What is each tool worth?', text: ['With memory for 3 results. Where luck plays a part, the average of 20 runs:'],
      bar: 'goals reached', rows: [['Both tools', '100%', 1, true], ['Price list only', '25%', 0.25, false], ['Calculator only', '6%', 0.06, false], ['No tools', '0%', 0, false]],
      decision: 'Both. Without the price list the calculator only makes wrong answers look exact.', tryIt: [['Calculator only', { tools: 'calculator', memory: 3 }], ['Price list only', { tools: 'prices', memory: 3 }]] },
    { question: 'Do more turns help?', text: ['With memory for 2 results. With 3 turns it reaches 3 goals, with 6 turns 6 goals, and with 10 turns still 6. The two it misses need three prices, and it goes in circles however long you let it.'],
      decision: 'A limit of 6. More turns help only if it is making progress. If it is stuck, they only cost more.', tryIt: [['10 turns, memory 2', { limit: 10 }], ['3 turns, memory 3', { limit: 3, memory: 3 }]] },
    { question: 'What is simplified here?', text: ['The thinking is a handful of rules, and the price list never fails. A real agent has a language model for its thinking. It can pick the wrong tool, misread a result, or believe it has finished when it has not.'],
      decision: 'Simple rules, so that every failure has one clear cause. Tools, memory, limits and the loop are the same in real agents.' },
  ],
  quiz: [
    q('From talking to doing', 'What is the difference between a chatbot and an agent?', 'An agent takes steps of its own to reach a goal', 'It uses tools, looks at the results and decides what to do next.', ['An agent has a face', 'What it looks like has nothing to do with it.'], ['An agent checks itself and therefore never makes mistakes', 'It makes them, and they can have consequences.'], ['An agent uses a bigger model', 'The model can be the same. What differs is that it acts in steps.']),
    q('Think, act, look', 'Why does the agent look at the result after every action?', 'Because the next step depends on what came back', 'Without looking it would carry on blindly.', ['To pass the time', 'Each look has a purpose: it decides what comes next.'], ['Because tools need a rest', 'Tools are ready at any time.'], ['To count how many tools it has left for the steps that follow', 'The tools are known from the start. The result decides the next step.']),
    q('Tools', 'An agent must work out 387 times 46. What should it do?', 'Use the calculator', 'Language models slip on large sums. A calculator does not.', ['Guess a number that sounds right', 'It will sound right, and be wrong.'], ['Search the price list', 'That holds prices, not sums.'], ['Work it out in its head', 'A language model guesses digits. A calculator does not.']),
    q('Keeping things in mind', 'An agent looks up the same two prices over and over. What is probably wrong?', 'It can only remember one result at a time', 'Each new price pushes out the other one.', ['The prices change all the time', 'Then it would see different numbers each time.'], ['It has too many tools', 'It is using the right tool. It just cannot keep the results.'], ['The calculator is broken', 'The calculator is not even used here. It keeps losing what it looked up.']),
    q('Knowing when to stop', 'Why does an agent need a limit of turns?', 'Without one it could go round in circles for ever', 'Every turn costs time and money.', ['So that it works faster', 'The limit does not speed it up. It only ends a hopeless search.'], ['So that it reaches the goal in the last turn at the latest', 'With a limit it sometimes stops before the goal. That is the price.'], ['So that it uses every tool once', 'A limit says nothing about which tools. It stops endless circling.']),
    q('A small slip travels far', 'The first price was invented, and the calculator did the rest. How good is the answer?', 'Wrong, though the sum itself is exact', 'A tool cannot repair a wrong number that goes in.', ['Right, because a calculator was used', 'It added up a wrong number correctly.'], ['Half right', 'Someone who pays by it gets the wrong total.'], ['Right, because most steps were right', 'One invented number at the start makes everything after it wrong.']),
    q('A small slip travels far', 'An agent may send mails and delete files. What is wise?', 'Have a person confirm steps that cannot be undone', 'A slip in a sum can be corrected. A deleted file may be gone.', ['Give it as many turns as possible, so that it can repair its own mistakes', 'More turns mean more chances for a slip.'], ['Trust it after one success', 'One success says little about the next goal.'], ['Take away all its tools', 'Then it can do nothing. Confirming the risky steps is enough.']),
  ],
};
