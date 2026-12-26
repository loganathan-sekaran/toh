// Why each example is built the way it is: the questions that came up, what was tried,
// what was measured, and what was decided. Shown in the app as a step-by-step guide.
//
// The numbers in the result rows were measured with the scripts in scripts/measure-*.js.
// Statements about earlier attempts come from the record of building this (those attempts
// no longer exist as code), as do the 120-run figures in the last Hanoi steps. A step can
// carry `tryIt`: settings the reader can load to see the effect for themselves.
//
// `rows` are results: [setting, outcome, bar, true if chosen]. `bar` is a share from 0 to 1,
// or 'failed' for a setting that did not finish, or null for no bar.

const HANOI = [
  {
    question: 'What should the model learn?',
    text: [
      'The original program here was a DQN. It learned a score for every arrangement of the discs. Arrangements triple with each disc (3 discs: 27, 8 discs: 6,561), so there is three times as much to learn each time, and nothing learned for 3 discs helps with 4.',
      'Replaying its seven saved models showed this. The best solved 3 discs in 8 moves (the fewest possible is 7). None solved a puzzle one disc bigger than it was trained on.',
    ],
    decision: 'Learn which move to make by a rule, not a score for every position. A rule stays the same size however many discs there are.',
  },
  {
    question: 'How can one network handle any number of discs?',
    text: [
      'A network with one input per disc has a fixed number of inputs, so it is tied to one size. The way out is to read the discs one at a time with the same weights for every disc, carrying a small memory along. That is a recurrent network.',
      'It reads the biggest disc first, because that is how the puzzle is solved by hand: where the biggest out-of-place disc must go decides where everything smaller has to move out of the way.',
    ],
    decision: 'A recurrent reader: one disc at a time, biggest first, same weights for all.',
  },
  {
    question: 'How much memory should it carry from disc to disc?',
    text: [
      'First try: a standard recurrent cell (a GRU) with 32 free-form numbers of memory. It played the sizes it trained on (up to 5 discs) perfectly, then chose the best move only 23% of the time on 8 discs and 16% on 20. It had memorised the small puzzles.',
      'So the memory was cut down to a handful of distinct "notes", one held at a time. Too few to memorise positions, which leaves finding the rule as the only way to succeed. The rule itself can be written with 6 notes, one for each move it might end up choosing. Fewer cannot work, because one note can only stand for one favourite move. Six is enough, because the move it has in mind also says where the smaller discs must go.',
      'Measured over 16 runs each, stopping at 200 attempts:',
    ],
    bar: 'share of runs that finished',
    rows: [
      ['4 notes', 'no run got past 2 discs', 'failed', false],
      ['6 notes', '6 of 16 finished, the rest stuck on 3 discs', 6 / 16, false],
      ['8 notes', 'all finished, 60 attempts', 1, false],
      ['12 notes', 'all finished, 38 attempts', 1, false],
      ['16 notes', 'all finished, 35 attempts', 1, true],
      ['24 notes', 'all finished, 33 attempts', 1, false],
    ],
    decision: '16 notes. With exactly 6 there is no slack and most runs never find the rule. Beyond 16 there is almost nothing to gain.',
    tryIt: [['Try 4 notes', { notes: 4 }], ['Try 6 notes', { notes: 6 }]],
  },
  {
    question: 'What teaches it, if nobody gives the answers?',
    text: [
      'Only a cost: every move costs 1 until the puzzle is solved. That is reinforcement learning.',
      'First try: let the network learn straight from that cost (a policy-gradient method). It did learn to solve small puzzles, but with detours, such as 3 discs in 8 moves and 5 discs in 37 to 39 where 31 is possible, and then it stopped improving. A cost that only arrives at the end of a long game is a weak signal for a network.',
      'What worked was splitting the job in two. A notebook (Q-learning) learns from the cost on small puzzles, where it can become exact. The network then learns to agree with the notebook, by ordinary backpropagation, which is a strong and steady signal.',
    ],
    decision: 'Q-learning notebook on small puzzles, and the network learns from the notebook. The notebook is not needed once the network has learned.',
  },
  {
    question: 'How curious should practice be?',
    text: [
      'Curiosity is the share of practice moves chosen at random instead of by the notebook\'s current best guess. Without any exploring, a learner can settle on the first thing that works.',
      'Median attempts to learn all 8 sizes, 16 runs each (all finished):',
    ],
    bar: 'attempts needed (shorter is better)',
    rows: [
      ['0%', '35 attempts', 35 / 88, false],
      ['5%', '37 attempts', 37 / 88, false],
      ['10%', '35 attempts', 35 / 88, true],
      ['30%', '40 attempts', 40 / 88, false],
      ['60%', '40 attempts', 40 / 88, false],
      ['100%', '74 attempts', 74 / 88, false],
    ],
    decision: '10%, though the measurement shows it hardly matters here. The notebook rates every untried move as if it might finish at once, so it tries everything once anyway. That optimism is doing the exploring. Fully random practice is clearly worse.',
    tryIt: [['Try 100% curiosity', { curiosity: 1 }]],
  },
  {
    question: 'How much practice after each failed attempt?',
    text: [
      'More practice per failure means fewer attempts are needed, but more practice in total. Median over 16 runs each (all finished):',
    ],
    bar: 'attempts needed (shorter is better)',
    rows: [
      ['15 moves', '88 attempts, 1,200 practice moves in all', 88 / 88, false],
      ['30 moves', '55 attempts, 1,410 in all', 55 / 88, false],
      ['60 moves', '42 attempts, 2,040 in all', 42 / 88, false],
      ['120 moves', '35 attempts, 3,240 in all', 35 / 88, true],
      ['240 moves', '31 attempts, 5,520 in all', 31 / 88, false],
      ['480 moves', '26 attempts, 8,640 in all', 26 / 88, false],
    ],
    decision: '120. Below that the attempts pile up. Above it the total practice doubles for a few attempts saved. If practice were expensive, 15 or 30 would be the better choice.',
    tryIt: [['Try 15 moves', { practiceMoves: 15 }], ['Try 480 moves', { practiceMoves: 480 }]],
  },
  {
    question: 'How big should each correction be?',
    text: [
      'The learning rate sets how far the weights move on each correction. Median attempts over 16 runs each, stopping at 200:',
    ],
    bar: 'attempts needed (shorter is better)',
    rows: [
      ['0.001', 'no run got past 2 discs', 'failed', false],
      ['0.003', 'all finished, 79 attempts', 79 / 88, false],
      ['0.01', 'all finished, 35 attempts', 35 / 88, true],
      ['0.03', 'all finished, 28 attempts', 28 / 88, false],
      ['0.1', 'all finished, 50 attempts', 50 / 88, false],
      ['0.3', 'all finished, 77 attempts', 77 / 88, false],
    ],
    decision: '0.01. Too small never gets going, too large keeps overshooting. Anything from 0.01 to 0.03 works well, and 0.03 was a little quicker in this measurement. A single run at 0.01 took anywhere from 23 to 62 attempts, so that gap is within the noise, and the more careful value was kept.',
    tryIt: [['Try 0.001', { rate: 0.001 }], ['Try 0.3', { rate: 0.3 }]],
  },
  {
    question: 'When is it ready for a bigger puzzle?',
    text: [
      'It starts on 1 disc and moves up one size at a time. Starting small matters: on a big puzzle a beginner almost never stumbles on the solution, so it gets nothing to learn from.',
      'Moving up too early is the danger. Solving a size once proves little, so two checks are made. On sizes up to 4 the network must agree with the notebook on every position the notebook is sure of. On every size it checks itself: from many positions, would playing one different move and then carrying on have been quicker? If so, it is not yet playing the shortest way.',
      'That self-check first looked at 80 positions (40 mixed-up ones and 40 from its own route). In 120 runs, one moved on with a longer route than necessary. With 300 positions, none of 120 did.',
    ],
    decision: 'Start at 1 disc. Move up only after agreeing with the notebook and passing the self-check on 300 positions. After every 15 failures on one size, loosen the weights and relearn from the notebook.',
  },
  {
    question: 'Did it work, and what went wrong on the way?',
    text: [
      'Over 120 runs, all learned 1 to 8 discs with the fewest moves at every size, in about 35 attempts. 119 then chose the best move in every random position with 50 discs they were tested on. One found a rule that holds up to 8 discs but not far beyond, which the end-of-run score reveals.',
      'A review of the code found a real mistake. When two moves looked equally good only because one had not been tried far enough, practice could teach the network the wrong one. Lessons now come only from moves that practice has proven. Measuring, and having the work checked, mattered as much as the design.',
    ],
    decision: 'Keep the test on sizes nobody practised. It is the only number that says whether a rule was learned.',
    tryIt: [['Compare a lookup table', { model: 'table' }], ['Compare a dense network', { model: 'dense' }]],
  },
];

const RIVER = [
  {
    question: 'Does a new puzzle need a new learner?',
    text: [
      'No. The learner asks a puzzle only six things: how many places a piece can be, which moves exist, the start position, a mixed-up position, whether a position is solved, and what a move does. The river crossing answers those in about 40 lines. Nothing in the learner changed.',
    ],
    decision: 'Same learner, same settings. Only the rules, the words and the picture are new.',
  },
  {
    question: 'Which model suits this puzzle?',
    text: [
      'This puzzle never grows. It has 10 safe positions, and practice visits them all. So the question from Hanoi is turned around: is a rule worth finding when everything can simply be remembered?',
      'Attempts needed to learn the 7 crossings, over 20 runs each:',
    ],
    bar: 'attempts needed (shorter is better)',
    rows: [
      ['Lookup table', '2 attempts in 19 runs, 3 in one', 2 / 157, true],
      ['Dense network', '2 attempts, every run', 2 / 157, false],
      ['Note reader', '19 in the middle case, from 7 to 157', 19 / 157, false],
    ],
    decision: 'A lookup table. The note reader has to learn by many small corrections what a table simply writes down, and gains nothing for the effort. Use the simplest model that covers the whole problem. The app still starts this puzzle with the note reader, so that you can see the difference for yourself.',
    tryIt: [['Try the lookup table', { model: 'table' }], ['Try the note reader', { model: 'reader' }]],
  },
  {
    question: 'Were the settings tuned again?',
    text: [
      'No. The learning rate, curiosity and practice amount are the ones chosen for Hanoi, and they were not tuned for this puzzle. With a lookup table none of them matter much, because a table has no learning rate and 120 practice moves cover all 10 positions many times over.',
    ],
    decision: 'Left as they were. Settings are worth tuning when the measurement shows they limit you, and here the choice of model decided everything.',
  },
];

const DIGITS = [
  {
    question: 'What kind of learning is this?',
    text: [
      'Every picture comes with its answer, so this is supervised learning. There is no trial and error and no notebook. The model answers, its ten outputs are compared with the label, and backpropagation corrects it directly.',
      'The pictures are 8 by 8 pixels, not the usual 28 by 28. That keeps the networks small enough to train on a phone in seconds and to draw every number they contain on one screen.',
    ],
    decision: 'Supervised learning on 8 by 8 digits: 1,200 pictures to learn from and 300 that are never trained on.',
  },
  {
    question: 'Why a convolutional network, and how many filters?',
    text: [
      'A stroke is the same stroke wherever it appears. A convolutional network uses that: each small 3 by 3 filter is slid over the whole picture, so one filter learns one stroke for every position at once.',
      'Score on the 300 unseen pictures after 600 corrections, lowest to highest of 5 runs:',
    ],
    bar: 'score on unseen pictures',
    rows: [
      ['1 filter', '40% to 80%', 0.6, false],
      ['2 filters', '85% to 92%', 0.885, false],
      ['3 filters', '84% to 96%', 0.9, false],
      ['6 filters', '92% to 97%', 0.945, true],
      ['12 filters', '92% to 96%', 0.94, false],
    ],
    decision: '6 filters (610 numbers). Fewer is unreliable from run to run. Twelve doubles the size for no gain.',
  },
  {
    question: 'What should it be compared with?',
    text: [
      'A dense network, where every hidden unit looks at the whole picture, with no sharing between positions. How many hidden units make the comparison fair? Unseen score after 600 corrections, 5 runs:',
    ],
    bar: 'score on unseen pictures',
    rows: [
      ['4 units (310 numbers)', '59% to 82%', 0.7, false],
      ['8 units (610 numbers)', '82% to 93%', 0.875, false],
      ['24 units (1,810 numbers)', '93% to 96%', 0.945, true],
      ['64 units (4,810 numbers)', '94% to 95%', 0.945, false],
    ],
    decision: '24 units, where it catches up with the convolutional network. Note the row with 8 units: at the same 610 numbers the dense network scores 82% to 93% against 92% to 97%. Sharing filters gets more out of each number.',
    tryIt: [['Try the dense network', { model: 'dense' }]],
  },
  {
    question: 'How big should each correction be?',
    text: ['Unseen score after 600 corrections with the convolutional network, 5 runs:'],
    bar: 'score on unseen pictures',
    rows: [
      ['0.003', '27% to 50%', 0.385, false],
      ['0.01', '74% to 88%', 0.81, false],
      ['0.03', '90% to 94%', 0.92, false],
      ['0.1', '92% to 97%', 0.945, true],
      ['0.3', '93% to 97%', 0.95, false],
      ['1', '9% to 92%', 0.5, false],
    ],
    decision: '0.1. Smaller values are still learning when the lesson ends. At 1 some runs fall apart completely (9% is worse than guessing). 0.3 scored the same as 0.1, and 0.1 is further from the edge.',
    tryIt: [['Try 0.003', { rate: 0.003 }], ['Try 1', { rate: 1 }]],
  },
  {
    question: 'How many pictures per correction, and how many corrections?',
    text: [
      'Each correction averages over a small batch of pictures. One picture at a time gives jumpy corrections. A big batch gives smooth ones but costs more work each.',
      'Unseen score after 600 corrections, 5 runs:',
    ],
    bar: 'score on unseen pictures',
    rows: [
      ['1 picture', '88% to 91%', 0.895, false],
      ['4 pictures', '92% to 96%', 0.94, false],
      ['16 pictures', '92% to 97%', 0.945, true],
      ['64 pictures', '95% to 97%', 0.96, false],
    ],
    decision: '16 per correction: nearly as good as 64 at a quarter of the work. And 600 corrections for the lesson: the score is 75% to 88% after 100, 90% to 93% after 300, 92% to 97% after 600, and only 95% to 98% after 2,000. "Train more" carries on if you want the rest.',
  },
  {
    question: 'How many labelled pictures does it need?',
    text: [
      'With few pictures a network can learn them by heart. The sign is a perfect score on the training pictures and a poor one on new pictures. This is overfitting. Convolutional network, 600 corrections, 5 runs:',
    ],
    bar: 'score on unseen pictures',
    rows: [
      ['20 pictures', '100% on those 20, 63% to 64% unseen', 0.635, false],
      ['50 pictures', '100% on those 50, 78% to 81% unseen', 0.795, false],
      ['100 pictures', '100% on those 100, 89% to 93% unseen', 0.91, false],
      ['300 pictures', '98% to 100%, 92% to 95% unseen', 0.935, false],
      ['1,200 pictures', '94% to 96%, 92% to 97% unseen', 0.945, true],
    ],
    decision: 'All 1,200. Always judge by pictures that were held back. The training score says how well it remembers, and only the unseen score says how well it reads.',
    tryIt: [['Try 20 pictures', { examples: 20 }]],
  },
  {
    question: 'Does it cope with something a little different?',
    text: [
      'The unseen pictures were moved one pixel to the right. The convolutional network dropped from 92%-97% to 44%-58%, and the dense network to 32%-44%. Nothing in the training pictures had taught them that position does not matter.',
      'The fix is to nudge each training picture by up to a pixel in a random direction (data augmentation). With that on, the convolutional network scores 75% to 88% on moved pictures after 600 corrections and 90% to 92% after 2,000. It costs a little on unmoved pictures at first (89% to 93% after 600) and is back to 94% to 96% after 2,000.',
    ],
    decision: 'Off by default, so that you can see the failure first. Turn "moved copies" on to see the fix. If the pictures you will meet can vary in some way, the training pictures must vary that way too.',
    tryIt: [['Try with moved copies', { moved: true }]],
  },
  {
    question: 'Would plain memory have done?',
    text: [
      'The third model keeps every picture it is shown and answers with the label of the most similar one. It scores 99% on unseen pictures and 67% on moved ones, better than both networks. With moved copies and 2,000 corrections (3 runs) it scores 95% to 97% on unseen pictures and 95% to 96% on moved ones.',
      'The price is size and speed. It keeps 76,800 numbers for the 1,200 pictures where the convolutional network keeps 610, and it has to compare against all of them for every answer. With moved copies it fills its limit of 2,000 pictures (128,000 numbers) and then learns nothing more.',
    ],
    decision: 'Memory is a fair choice here: the data is small and new pictures look like stored ones. A network earns its place when there is too much to store, or answers must be quick, or new cases differ from old ones.',
    tryIt: [['Try the nearest-example memory', { model: 'nearest' }]],
  },
];

const DESIGN_NOTES = { hanoi: HANOI, river: RIVER, digits: DIGITS };
for (const lesson of require('./lessons').TRAINED) DESIGN_NOTES[lesson.key] = lesson.notes;

module.exports = { DESIGN_NOTES };
