# Why each example is built the way it is

Written from `app/design-notes.js` by `npm run notes`. Edit that file, not this one. The same text is shown in the app under "Why it is built this way".
The numbers in the tables come from `app/scripts/measure-hanoi.js`, `measure-river.js` and `measure-digits.js`.

## Tower of Hanoi

### 1. What should the model learn?

The original program here was a DQN. It learned a score for every arrangement of the discs. Arrangements triple with each disc (3 discs: 27, 8 discs: 6,561), so there is three times as much to learn each time, and nothing learned for 3 discs helps with 4.

Replaying its seven saved models showed this. The best solved 3 discs in 8 moves (the fewest possible is 7). None solved a puzzle one disc bigger than it was trained on.

**Decision.** Learn which move to make by a rule, not a score for every position. A rule stays the same size however many discs there are.

### 2. How can one network handle any number of discs?

A network with one input per disc has a fixed number of inputs, so it is tied to one size. The way out is to read the discs one at a time with the same weights for every disc, carrying a small memory along. That is a recurrent network.

It reads the biggest disc first, because that is how the puzzle is solved by hand: where the biggest out-of-place disc must go decides where everything smaller has to move out of the way.

**Decision.** A recurrent reader: one disc at a time, biggest first, same weights for all.

### 3. How much memory should it carry from disc to disc?

First try: a standard recurrent cell (a GRU) with 32 free-form numbers of memory. It played the sizes it trained on (up to 5 discs) perfectly, then chose the best move only 23% of the time on 8 discs and 16% on 20. It had memorised the small puzzles.

So the memory was cut down to a handful of distinct "notes", one held at a time. Too few to memorise positions, which leaves finding the rule as the only way to succeed. The rule itself can be written with 6 notes, one for each move it might end up choosing. Fewer cannot work, because one note can only stand for one favourite move. Six is enough, because the move it has in mind also says where the smaller discs must go.

Measured over 16 runs each, stopping at 200 attempts:

| Setting | Result |
| --- | --- |
| 4 notes | no run got past 2 discs |
| 6 notes | 6 of 16 finished, the rest stuck on 3 discs |
| 8 notes | all finished, 60 attempts |
| 12 notes | all finished, 38 attempts |
| **16 notes (chosen)** | all finished, 35 attempts |
| 24 notes | all finished, 33 attempts |

**Decision.** 16 notes. With exactly 6 there is no slack and most runs never find the rule. Beyond 16 there is almost nothing to gain.

### 4. What teaches it, if nobody gives the answers?

Only a cost: every move costs 1 until the puzzle is solved. That is reinforcement learning.

First try: let the network learn straight from that cost (a policy-gradient method). It did learn to solve small puzzles, but with detours, such as 3 discs in 8 moves and 5 discs in 37 to 39 where 31 is possible, and then it stopped improving. A cost that only arrives at the end of a long game is a weak signal for a network.

What worked was splitting the job in two. A notebook (Q-learning) learns from the cost on small puzzles, where it can become exact. The network then learns to agree with the notebook, by ordinary backpropagation, which is a strong and steady signal.

**Decision.** Q-learning notebook on small puzzles, and the network learns from the notebook. The notebook is not needed once the network has learned.

### 5. How curious should practice be?

Curiosity is the share of practice moves chosen at random instead of by the notebook's current best guess. Without any exploring, a learner can settle on the first thing that works.

Median attempts to learn all 8 sizes, 16 runs each (all finished):

| Setting | Result |
| --- | --- |
| 0% | 35 attempts |
| 5% | 37 attempts |
| **10% (chosen)** | 35 attempts |
| 30% | 40 attempts |
| 60% | 40 attempts |
| 100% | 74 attempts |

**Decision.** 10%, though the measurement shows it hardly matters here. The notebook rates every untried move as if it might finish at once, so it tries everything once anyway. That optimism is doing the exploring. Fully random practice is clearly worse.

### 6. How much practice after each failed attempt?

More practice per failure means fewer attempts are needed, but more practice in total. Median over 16 runs each (all finished):

| Setting | Result |
| --- | --- |
| 15 moves | 88 attempts, 1,200 practice moves in all |
| 30 moves | 55 attempts, 1,410 in all |
| 60 moves | 42 attempts, 2,040 in all |
| **120 moves (chosen)** | 35 attempts, 3,240 in all |
| 240 moves | 31 attempts, 5,520 in all |
| 480 moves | 26 attempts, 8,640 in all |

**Decision.** 120. Below that the attempts pile up. Above it the total practice doubles for a few attempts saved. If practice were expensive, 15 or 30 would be the better choice.

### 7. How big should each correction be?

The learning rate sets how far the weights move on each correction. Median attempts over 16 runs each, stopping at 200:

| Setting | Result |
| --- | --- |
| 0.001 | no run got past 2 discs |
| 0.003 | all finished, 79 attempts |
| **0.01 (chosen)** | all finished, 35 attempts |
| 0.03 | all finished, 28 attempts |
| 0.1 | all finished, 50 attempts |
| 0.3 | all finished, 77 attempts |

**Decision.** 0.01. Too small never gets going, too large keeps overshooting. Anything from 0.01 to 0.03 works well, and 0.03 was a little quicker in this measurement. A single run at 0.01 took anywhere from 23 to 62 attempts, so that gap is within the noise, and the more careful value was kept.

### 8. When is it ready for a bigger puzzle?

It starts on 1 disc and moves up one size at a time. Starting small matters: on a big puzzle a beginner almost never stumbles on the solution, so it gets nothing to learn from.

Moving up too early is the danger. Solving a size once proves little, so two checks are made. On sizes up to 4 the network must agree with the notebook on every position the notebook is sure of. On every size it checks itself: from many positions, would playing one different move and then carrying on have been quicker? If so, it is not yet playing the shortest way.

That self-check first looked at 80 positions (40 mixed-up ones and 40 from its own route). In 120 runs, one moved on with a longer route than necessary. With 300 positions, none of 120 did.

**Decision.** Start at 1 disc. Move up only after agreeing with the notebook and passing the self-check on 300 positions. After every 15 failures on one size, loosen the weights and relearn from the notebook.

### 9. Did it work, and what went wrong on the way?

Over 120 runs, all learned 1 to 8 discs with the fewest moves at every size, in about 35 attempts. 119 then chose the best move in every random position with 50 discs they were tested on. One found a rule that holds up to 8 discs but not far beyond, which the end-of-run score reveals.

A review of the code found a real mistake. When two moves looked equally good only because one had not been tried far enough, practice could teach the network the wrong one. Lessons now come only from moves that practice has proven. Measuring, and having the work checked, mattered as much as the design.

**Decision.** Keep the test on sizes nobody practised. It is the only number that says whether a rule was learned.

## River crossing

### 1. Does a new puzzle need a new learner?

No. The learner asks a puzzle only six things: how many places a piece can be, which moves exist, the start position, a mixed-up position, whether a position is solved, and what a move does. The river crossing answers those in about 40 lines. Nothing in the learner changed.

**Decision.** Same learner, same settings. Only the rules, the words and the picture are new.

### 2. Which model suits this puzzle?

This puzzle never grows. It has 10 safe positions, and practice visits them all. So the question from Hanoi is turned around: is a rule worth finding when everything can simply be remembered?

Attempts needed to learn the 7 crossings, over 20 runs each:

| Setting | Result |
| --- | --- |
| **Lookup table (chosen)** | 2 attempts in 19 runs, 3 in one |
| Dense network | 2 attempts, every run |
| Note reader | 19 in the middle case, from 7 to 157 |

**Decision.** A lookup table. The note reader has to learn by many small corrections what a table simply writes down, and gains nothing for the effort. Use the simplest model that covers the whole problem. The app still starts this puzzle with the note reader, so that you can see the difference for yourself.

### 3. Were the settings tuned again?

No. The learning rate, curiosity and practice amount are the ones chosen for Hanoi, and they were not tuned for this puzzle. With a lookup table none of them matter much, because a table has no learning rate and 120 practice moves cover all 10 positions many times over.

**Decision.** Left as they were. Settings are worth tuning when the measurement shows they limit you, and here the choice of model decided everything.

## Handwritten digits

### 1. What kind of learning is this?

Every picture comes with its answer, so this is supervised learning. There is no trial and error and no notebook. The model answers, its ten outputs are compared with the label, and backpropagation corrects it directly.

The pictures are 8 by 8 pixels, not the usual 28 by 28. That keeps the networks small enough to train on a phone in seconds and to draw every number they contain on one screen.

**Decision.** Supervised learning on 8 by 8 digits: 1,200 pictures to learn from and 300 that are never trained on.

### 2. Why a convolutional network, and how many filters?

A stroke is the same stroke wherever it appears. A convolutional network uses that: each small 3 by 3 filter is slid over the whole picture, so one filter learns one stroke for every position at once.

Score on the 300 unseen pictures after 600 corrections, lowest to highest of 5 runs:

| Setting | Result |
| --- | --- |
| 1 filter | 40% to 80% |
| 2 filters | 85% to 92% |
| 3 filters | 84% to 96% |
| **6 filters (chosen)** | 92% to 97% |
| 12 filters | 92% to 96% |

**Decision.** 6 filters (610 numbers). Fewer is unreliable from run to run. Twelve doubles the size for no gain.

### 3. What should it be compared with?

A dense network, where every hidden unit looks at the whole picture, with no sharing between positions. How many hidden units make the comparison fair? Unseen score after 600 corrections, 5 runs:

| Setting | Result |
| --- | --- |
| 4 units (310 numbers) | 59% to 82% |
| 8 units (610 numbers) | 82% to 93% |
| **24 units (1,810 numbers) (chosen)** | 93% to 96% |
| 64 units (4,810 numbers) | 94% to 95% |

**Decision.** 24 units, where it catches up with the convolutional network. Note the row with 8 units: at the same 610 numbers the dense network scores 82% to 93% against 92% to 97%. Sharing filters gets more out of each number.

### 4. How big should each correction be?

Unseen score after 600 corrections with the convolutional network, 5 runs:

| Setting | Result |
| --- | --- |
| 0.003 | 27% to 50% |
| 0.01 | 74% to 88% |
| 0.03 | 90% to 94% |
| **0.1 (chosen)** | 92% to 97% |
| 0.3 | 93% to 97% |
| 1 | 9% to 92% |

**Decision.** 0.1. Smaller values are still learning when the lesson ends. At 1 some runs fall apart completely (9% is worse than guessing). 0.3 scored the same as 0.1, and 0.1 is further from the edge.

### 5. How many pictures per correction, and how many corrections?

Each correction averages over a small batch of pictures. One picture at a time gives jumpy corrections. A big batch gives smooth ones but costs more work each.

Unseen score after 600 corrections, 5 runs:

| Setting | Result |
| --- | --- |
| 1 picture | 88% to 91% |
| 4 pictures | 92% to 96% |
| **16 pictures (chosen)** | 92% to 97% |
| 64 pictures | 95% to 97% |

**Decision.** 16 per correction: nearly as good as 64 at a quarter of the work. And 600 corrections for the lesson: the score is 75% to 88% after 100, 90% to 93% after 300, 92% to 97% after 600, and only 95% to 98% after 2,000. "Train more" carries on if you want the rest.

### 6. How many labelled pictures does it need?

With few pictures a network can learn them by heart. The sign is a perfect score on the training pictures and a poor one on new pictures. This is overfitting. Convolutional network, 600 corrections, 5 runs:

| Setting | Result |
| --- | --- |
| 20 pictures | 100% on those 20, 63% to 64% unseen |
| 50 pictures | 100% on those 50, 78% to 81% unseen |
| 100 pictures | 100% on those 100, 89% to 93% unseen |
| 300 pictures | 98% to 100%, 92% to 95% unseen |
| **1,200 pictures (chosen)** | 94% to 96%, 92% to 97% unseen |

**Decision.** All 1,200. Always judge by pictures that were held back. The training score says how well it remembers, and only the unseen score says how well it reads.

### 7. Does it cope with something a little different?

The unseen pictures were moved one pixel to the right. The convolutional network dropped from 92%-97% to 44%-58%, and the dense network to 32%-44%. Nothing in the training pictures had taught them that position does not matter.

The fix is to nudge each training picture by up to a pixel in a random direction (data augmentation). With that on, the convolutional network scores 75% to 88% on moved pictures after 600 corrections and 90% to 92% after 2,000. It costs a little on unmoved pictures at first (89% to 93% after 600) and is back to 94% to 96% after 2,000.

**Decision.** Off by default, so that you can see the failure first. Turn "moved copies" on to see the fix. If the pictures you will meet can vary in some way, the training pictures must vary that way too.

### 8. Would plain memory have done?

The third model keeps every picture it is shown and answers with the label of the most similar one. It scores 99% on unseen pictures and 67% on moved ones, better than both networks. With moved copies and 2,000 corrections (3 runs) it scores 95% to 97% on unseen pictures and 95% to 96% on moved ones.

The price is size and speed. It keeps 76,800 numbers for the 1,200 pictures where the convolutional network keeps 610, and it has to compare against all of them for every answer. With moved copies it fills its limit of 2,000 pictures (128,000 numbers) and then learns nothing more.

**Decision.** Memory is a fair choice here: the data is small and new pictures look like stored ones. A network earns its place when there is too much to store, or answers must be quick, or new cases differ from old ones.
