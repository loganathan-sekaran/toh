# Why each example is built the way it is

Written from `app/design-notes.js` and `app/lessons/` by `npm run notes`. Edit those files, not this one. The same text is shown in the app under "Why it is built this way".
The numbers in the tables come from `app/scripts/measure-hanoi.js`, `measure-river.js`, `measure-digits.js` and `measure-lessons.js`.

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

## One neuron: house prices

### 1. What is the simplest model that could work?

Always start with something that cannot be beaten for simplicity, so you know what a real model has to beat. Here that is saying the average price for every house.

Then try the smallest thing that uses the input: one neuron, with two numbers. Then something that can remember every sale.

The average miss on new houses, middle of 10 runs:

| Setting | Result |
| --- | --- |
| Always the average | misses by 65 thousand |
| **One neuron (chosen)** | misses by 19 thousand |
| Nearest house | misses by 29 thousand, though it misses by nothing on its own houses |

**Decision.** One neuron. It beats the average by a wide margin, and it beats a perfect memory because it ignores the luck.

### 2. How big should each correction be?

The only way to know is to try sizes three times apart and look. Miss on new houses after 100 corrections, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 0.003 | misses by 88 thousand: not there yet |
| 0.01 | misses by 21 thousand |
| 0.03 | misses by 19 thousand |
| **0.1 (chosen)** | misses by 19 thousand |
| 0.3 | misses by 19 thousand |
| 0.7 | blows up in every run |

**Decision.** 0.1. Anything from 0.03 to 0.3 ends in the same place, and 0.1 sits in the middle: quick, and well below the size where it blows up. The limit depends on the numbers going in, which is why inputs are kept near 1.

### 3. How many examples are enough?

A line has two numbers to find, so two houses are enough to draw one. But with few houses, their luck bends the line. Miss on new houses, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 3 houses | misses by 25 thousand (10 on its own) |
| 10 houses | misses by 23 thousand (17 on its own) |
| **30 houses (chosen)** | misses by 19 thousand (20 on its own) |
| 100 houses | misses by 21 thousand (19 on its own) |

**Decision.** 30 houses. The difference between 30 and 100 is only luck from run to run. A model this simple has little more to learn, and what remains is luck in the prices. Extra examples help most when the model has many numbers to find.

## Decision boundaries

### 1. Does it need hidden units at all?

Try the simplest network first. If a straight line does the job, anything more is waste.

On the two sides pattern, one neuron with no hidden units gets every new dot right. On the opposite corners pattern, the same neuron does no better than a coin toss, however long it trains. Accuracy on new dots, middle of 10 runs of 600 corrections, opposite corners:

| Setting | Result |
| --- | --- |
| 0 units | 50%, a coin toss |
| 2 units | 96%, but as low as 64% in one run |
| 3 units | 98%, but as low as 72% in one run |
| **4 units (chosen)** | 99%, never below 98% |
| 8 units | 99%, never below 98% |

**Decision.** 4 units. Two are enough on paper, because two lines can fence off the corners. But then every unit must land in the right place, and an unlucky start gets stuck. A little slack makes it reliable.

### 2. Wider, or deeper?

The two spirals need a much more winding border. You can add units to the one layer, or add a second layer. Accuracy on new dots, middle of 10 runs of 600 corrections:

| Setting | Result |
| --- | --- |
| 4 units, 1 layer | 80% |
| 8 units, 1 layer | 83% |
| 16 units, 1 layer | 94% |
| 8 units, 2 layers | 97%, but one run got stuck at 46% |
| **16 units, 2 layers (chosen)** | 99%, never below 89% |

**Decision.** For the spirals, 16 units in 2 layers. Depth helps more than width here, and width makes depth dependable.

### 3. Which learning rate?

Measured with 8 units on the opposite corners pattern, middle of 10 runs of 600 corrections. The accuracy is nearly the same from 0.003 up, so the error is the better guide:

| Setting | Result |
| --- | --- |
| 0.001 | error 0.66, still nearly guessing |
| 0.003 | error 0.23 |
| 0.01 | error 0.03 |
| **0.03 (chosen)** | error 0.02 |
| 0.1 | error 0.02 |
| 0.3 | error 0.02, but 0.12 in the worst run |

**Decision.** 0.03. It is the smallest that reaches the lowest error in the time given.

## Three kinds of flower

### 1. Which measurements should it see?

Look at the data before choosing a model. Plotted by petals, the three kinds stand nearly apart. Plotted by sepals, two of them overlap. Accuracy on new flowers with the simplest model, average of 20 different splits of the flowers:

| Setting | Result |
| --- | --- |
| **Petals only (chosen)** | 96% |
| Sepals only | 79% |
| All four | 95% |

**Decision.** The two petal measurements. Adding the sepals brings nothing for this model, and two numbers can be drawn, so you can see what it does.

### 2. Does it need hidden units?

If straight borders are enough, hidden units are waste. Accuracy on new flowers from the petals, average of 20 splits:

| Setting | Result |
| --- | --- |
| **No hidden units (chosen)** | 96% |
| 8 hidden units | 97% |
| Nearest flower | 98% |

**Decision.** No hidden units. The others look one or two points better, but that is less than one flower in 50. When two models score the same, take the simpler one.

### 3. What does a memory do with bad measurements?

With good measurements the nearest flower model is excellent. Give every model only the sepals, and it falls the furthest. Accuracy on new flowers, average of 20 splits:

| Setting | Result |
| --- | --- |
| No hidden units, sepals | 79% on new, 79% on its own |
| 8 hidden units, sepals | 79% on new, 81% on its own |
| Nearest flower, sepals | 73% on new, 94% on its own |

**Decision.** Where kinds overlap, copying the single closest flower copies its luck too. The gap between 94% and 73% is what overfitting looks like.

### 4. Which learning rate?

Accuracy on new flowers after 200 corrections, average of 20 splits:

| Setting | Result |
| --- | --- |
| 0.001 | 42%, barely started |
| 0.003 | 68% |
| 0.01 | 90% |
| **0.03 (chosen)** | 96% |
| 0.1 | 97% |
| 0.3 | 97% |

**Decision.** 0.03. Larger rates get there sooner and end in the same place, but at 0.03 you can follow the borders as they move.

## Deciding by questions

### 1. How many questions?

One label in ten is wrong here, as it may be in real data. A ring, the middle of 21 runs, on new dots with their right colours:

| Setting | Result |
| --- | --- |
| 1 question | 68% |
| 3 questions | 92% |
| **7 questions (chosen)** | 95% |
| 15 questions | 91% |
| 40 questions | 88%, with 100% on its own dots |

**Decision.** 7. After that it learns the wrong labels, and new dots pay for it.

### 2. One tree or a forest?

Here every tree may ask 40 questions, which is far too many for one. The middle of 21 runs, and the worst:

| Setting | Result |
| --- | --- |
| 1 tree | 88%, worst 75% |
| 5 trees | 91%, worst 85% |
| 25 trees | 93%, worst 84% |

**Decision.** One tree, because you can read it. When only the score counts, take the forest.

### 3. Is a tree good at every pattern?

Its cuts go straight up or straight across. Opposite corners are hard for it, because no first question helps: each half stays as mixed as before. So the first cut is nearly a matter of luck.

**Decision.** The ring. It shows how straight cuts can still close in a round shape.

## Finding groups

### 1. How should the centres start?

The plainest way is to start on random dots. Over 200 runs with four tight groups, that found the real groups only 58% of the time. Starting far apart found them every time.

Share of 200 runs that found the real groups:

| Setting | Result |
| --- | --- |
| Random, 3 groups | 84% |
| Random, 4 groups | 58% |
| Random, 5 groups | 39% |
| Far apart, 4 groups | 100% |
| Far apart, 5 groups | 100% |

**Decision.** In real work, start far apart, or start many times and keep the best. This lesson starts at random on purpose, so that you see it get stuck.

### 2. How do you choose the number of groups?

The average distance always falls as centres are added, so the lowest distance is not the best answer. Look for where it stops falling fast. With four tight groups, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 2 centres | 0.55 |
| 3 centres | 0.33 |
| **4 centres (chosen)** | 0.12 |
| 5 centres | 0.12 |
| 6 centres | 0.11 |

**Decision.** Four. Going from 3 to 4 cuts the distance to about a third. Going from 4 to 5 changes almost nothing. That bend is the elbow.

### 3. Why not use a neural network?

A network learns from right answers, and there are none here. K-means needs only distances, has no learning rate, settles in a handful of steps, and its result, a few centres, is easy to explain.

Its weakness is that it only finds round groups of similar size.

**Decision.** Use the simple method when it fits. Try it on data of your own before reaching for something bigger.

## Squeeze and rebuild

### 1. How many numbers should fit through the gap?

Fewer numbers squeeze harder and lose more. With the digits 0 to 2, the average difference in a pixel of a new picture after 600 corrections, middle of 10 runs. Always drawing the average picture scores 19.3%.

| Setting | Result |
| --- | --- |
| 1 number | 14.8%, and in the worst run no better than the average picture |
| **2 numbers (chosen)** | 11.9% |
| 4 numbers | 9.3% |
| 8 numbers | 7.0% |
| 16 numbers | 6.3% |

**Decision.** 2 numbers. The copies are not the sharpest, but two numbers can be drawn as a map, and seeing the map is the point of this lesson. For real use, take the number where more stops helping, here about 8.

### 2. How many kinds of picture can share two numbers?

More kinds of digit have to share the same small map, and it gets crowded. Always drawing the average scores 19% to 20%. Middle of 5 to 10 runs:

| Setting | Result |
| --- | --- |
| **Digits 0 to 2 (chosen)** | 11.9% |
| Digits 0 to 4 | 14.5% |
| Digits 0 to 9 | 16.7%, mostly blurs |
| Digits 0 to 9 with 8 numbers | 9.2% |

**Decision.** Start with three digits. For all ten, open the gap to 8 numbers.

### 3. Why these layers and this learning rate?

The network goes from 64 pixels to 32 units, to the gap, to 32 units and back to 64 pixels. The 32 units on each side let it bend: without them it could only add and subtract fixed patterns.

Difference in a pixel after 600 corrections, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 0.001 | 15.0% |
| 0.003 | 12.8% |
| **0.01 (chosen)** | 11.9% |
| 0.03 | 12.5%, but one run never learned |

**Decision.** 0.01. It learns the most in the time given, and every run succeeded.

## Next letter

### 1. How much of the word must it remember?

The simplest language model counts which letter follows which. It takes no training, so any network has to beat it. Letters it hesitates between in villages it never saw, middle of 6 runs of 300 corrections:

| Setting | Result |
| --- | --- |
| Last letter only | 6.2 |
| Last two letters | 3.8 |
| **Recurrent network (chosen)** | 2.3 |

**Decision.** The recurrent network. Knowing how the word began is worth the trouble of training.

### 2. How big should the memory be?

Same measure, middle of 6 runs of 300 corrections:

| Setting | Result |
| --- | --- |
| 4 numbers | 7.1, worse than counting letters |
| 8 numbers | 4.1 |
| 16 numbers | 2.4 |
| **24 numbers (chosen)** | 2.3 |
| 32 numbers | 2.2 |

**Decision.** 24. Beyond 16 there is almost nothing to gain, and every number costs time.

### 3. Does it invent, or repeat what it read?

A trained model was asked for 200 words, three times over. About half were villages from its own list. One to four in a hundred were real villages it had never been shown, kept back for the test. The rest, nearly half, were new combinations or slips.

**Decision.** Both. That is worth remembering with any text machine: part of what sounds new is repeated, and nothing in the text tells you which part.

### 4. What if the words have no pattern?

The animal names share few building blocks. After 300 corrections the network hesitates between 5.5 letters on its own animals, and 17.7 on new ones. Counting the last letter does no worse, with 16.0. More training makes new animals more surprising, not less.

**Decision.** The villages are the default, because they have a rule to find. The animals are there to show what happens when there is none.

## Word meanings

### 1. How far should "near" reach?

Measured as the share of each word's three closest words that are of the same kind. Middle of 10 runs of 600 corrections:

| Setting | Result |
| --- | --- |
| 1 word away | 71% |
| 2 words away | 83% |
| **3 words away (chosen)** | 100% |
| 4 words away | 100%, but 63% in the worst run |

**Decision.** 3. The direct neighbours are often "the" and "a", which stand beside every kind of word. The telling words, such as "straw" or "wheels", stand further away.

### 2. How much must it read?

Middle of 10 runs of 600 corrections each. The number of corrections is the same, only the number of different sentences changes:

| Setting | Result |
| --- | --- |
| 20 sentences | 38% |
| 50 sentences | 77% |
| 100 sentences | 85% |
| **400 sentences (chosen)** | 100% |

**Decision.** 400. Reading the same few sentences again and again does not replace reading more of them.

### 3. How many numbers for each word?

More numbers give the words more room to spread out. Middle of 10 runs, and the worst run:

| Setting | Result |
| --- | --- |
| 1 number | 46%, worst 44% |
| **2 numbers (chosen)** | 100%, worst 77% |
| 3 numbers | 100%, worst 88% |
| 8 numbers | 100%, worst 100% |

**Decision.** 2, so that you can see the map. If only the result counted it would be 8, because then the kinds never get in each other's way.

## Happy or sad?

### 1. Are single words enough?

Without any "not", yes: every new sentence is right. With "not" in the training sentences, single words cannot cope, however long they train. Accuracy on new sentences, middle of 10 runs of 300 corrections:

| Setting | Result |
| --- | --- |
| Words, no "not" in training | 100% |
| Words, "not" in one in five | 76% |
| Words, "not" in half | 45%, no better than a coin |
| Pairs, "not" in one in five | 89% |
| Pairs, "not" in half | 95% |

**Decision.** The lesson starts with single words, so that you run into the wall first. Then let it look at pairs.

### 2. Is a perfect score a good sign?

Trained without "not", both models score 100% on new sentences of the same sort. On the 60 sentences with "not" they score 0%. They are not guessing there: they are wrong every time, because "good" makes them sure.

| Setting | Result |
| --- | --- |
| Pairs, none in training | 0% |
| Pairs, in one in five | 55% |
| Pairs, in half | 100% |

**Decision.** Test on the kind of thing you will meet later, and not only on more of the same.

### 3. Which learning rate?

Words and pairs with some "not", accuracy on new sentences, middle of 10 runs of 300 corrections:

| Setting | Result |
| --- | --- |
| 0.01 | 61% |
| 0.1 | 82% |
| 0.3 | 85% |
| **1 (chosen)** | 89% |
| 3 | 95% |

**Decision.** 1. A larger rate does even better here, because most weights are seldom touched. 1 is slow enough to follow.

## Where to look

### 1. Does choosing help at all?

The rival mixes all items equally. Right answers on the look-up task with 5 people, middle of 10 runs:

| Setting | Result |
| --- | --- |
| Everything equally | 40%, thanks to numbers that come up twice |
| Learned attention, 100 corrections | 99% |
| **Learned attention, 300 corrections (chosen)** | 100% |

**Decision.** Attention. The rival has all the same facts in front of it. What it lacks is the choice.

### 2. How many numbers does a query need?

Eight names have to be told apart. After 300 corrections, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 1 number | 53% |
| 2 numbers | 94% |
| **4 numbers (chosen)** | 100% |
| 8 numbers | 100% |

**Decision.** 4. Two are enough in the end, since names can be arranged in a circle, but it takes longer to get there.

### 3. Which learning rate?

Attention on the right answer after 300 corrections, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 0.001 | 42% |
| 0.003 | 71% |
| **0.01 (chosen)** | 100% |
| 0.03 | 100% |
| 0.1 | 100% |

**Decision.** 0.01. Larger rates work too, but then it is over before you have seen it happen.

### 4. What was left out?

In a real transformer the items also have values, separate from their keys, there are many attentions side by side, called heads, and layers are stacked. Here the value is simply the number an item holds.

**Decision.** One head, one layer, nothing else. Every part you see is needed, and you can watch all of it at once.

## Maze

### 1. Why keep a table and not use a network?

There are 64 squares and 4 ways to go, so 256 numbers hold everything there is to know. A table that small fills up quickly and is never confused.

The Tower of Hanoi lesson shows the other case, where the positions are too many for a table and a network has to find the rule.

**Decision.** A table. Use a network when there are too many situations to list.

### 2. How curious should it be?

The usual advice is to explore a little. Here, surprisingly, it learns the two rooms just as well with none. The reason is the small cost of each move: a way it has tried looks slightly bad, so one it has not tried looks better, and it explores anyway.

What does matter is too much curiosity. Share of the last 20 attempts that reached the goal, after 100 attempts, middle of 20 runs:

| Setting | Result |
| --- | --- |
| 0% | 100% |
| **10% (chosen)** | 100% |
| 60% | 100%, but by long detours |
| 100% | 25% |

**Decision.** 10%. It costs little, and it protects against settling too early.

### 3. How patient must it be?

On the winding path the goal is 35 moves away. With patience at 50%, the value of the goal halves with every move, and next to nothing of it is left at the start. Runs that found the shortest route after 60 attempts, middle of 20 runs:

| Setting | Result |
| --- | --- |
| 50% | no route yet in any run |
| 80% | found it in most runs |
| **90% (chosen)** | found it in every run |
| 99% | found it in every run |

**Decision.** 90%. The further away the reward, the more patience it takes.

### 4. Is the shortest way always the best?

In the maze with pits the shortest route has 7 moves and runs right beside them. On a firm floor it learns that route. Then the floor was made slippery. Length of its favourite route after 400 attempts, middle of 20 runs:

| Setting | Result |
| --- | --- |
| Firm floor | 7 moves, the shortest |
| 10% slippery | 11 moves, a detour away from the pits |
| 30% slippery | 11 moves, and in some runs no steady route |

**Decision.** Nobody told it to be careful. The falls were in the reward, and the detour follows from them.

### 5. Which learning rate?

Nothing is left to luck in this maze on a firm floor, so one experience can be believed fully. After 100 attempts, 0.03 had no route in any of 20 runs. Every rate from 0.1 to 1 had one.

**Decision.** 0.5. It is quick, and it still averages a little when the floor is slippery.

## Chess

### 1. How little can it know and still learn?

The simplest useful thing is one number for each kind of piece: five numbers. The other choice here is a number for every kind on every square, 384 of them. That can say that a knight belongs in the middle, but there is far more to find out.

To compare, each played 20 games against a player with the numbers from chess books, 1, 3, 3, 5 and 9, who looks ahead just as far. Half of the points means equally good. After 100 practice games, middle of 7 runs:

| Setting | Result |
| --- | --- |
| **Five numbers (chosen)** | 35% of the points |
| 384 numbers | 13% of the points |

**Decision.** Five numbers for learning in front of your eyes. The players you can choose under Play have 384, because they had 40,000 games to learn them.

### 2. How curious should it be?

Without any random moves, its games against itself look much alike, and it learns little from them. With only random moves, it never sees what good play leads to. Points against the player from the books after 100 games, middle of 7 runs:

| Setting | Result |
| --- | --- |
| 0% | 7% |
| 10% | 15% |
| **30% (chosen)** | 35% |
| 60% | 23% |
| 100% | 7% |

**Decision.** 30%, far more than in the maze. A chess position can go on in so many ways that it pays to look around.

### 3. Why does it look at old games again?

The simplest way is to learn from the last game and forget it. But whatever happened in that one game then pulls all the numbers its way. So it keeps up to 24,000 positions, and after each game it looks at 400 of them, drawn by lot. Points after 100 games, middle of 7 runs:

| Setting | Result |
| --- | --- |
| Only the newest 6 positions | 15% |
| **Positions from all games (chosen)** | 35% |

**Decision.** Keep the old games. It costs some memory and makes every game count many times.

### 4. How big should each correction be?

Points against the player from the books after 100 games, middle of 7 runs. The runs differ a lot from each other, so small differences here mean nothing:

| Setting | Result |
| --- | --- |
| 0.0003 | 15% |
| 0.001 | 35% |
| **0.003 (chosen)** | 35% |
| 0.01 | 15% |
| 0.03 | 28% |

**Decision.** 0.003. Smaller ones have not got far enough after 100 games, and larger ones jump about.

### 5. How far does it get?

With five numbers and 400 games it is about as good as the player from the books. It has found out for itself what people learned over centuries, but it does not get beyond that, because five numbers cannot say more.

The players under Play were trained on a computer before the app was made, by the same method. Points against the player from the books, 60 games each:

| Setting | Result |
| --- | --- |
| Five numbers, 400 games | 45% |
| 384 numbers, 1,000 games | 9% |
| 384 numbers, 5,000 games | 23% |
| **384 numbers, 40,000 games (chosen)** | 62% |

**Decision.** The bigger model needs a hundred times as many games, and then goes further. Against a good human player it would still lose, because it hardly looks ahead.

## Forger and detective

### 1. How do you know that a forger is good?

The error of each network says little, because it depends on how good the other one is. So this lesson compares the two crowds of dots directly, and checks how many of the real places have a fake close by.

**Decision.** Judge a GAN from outside, by what it makes, and not by its own error.

### 2. Which learning rate?

This is where GANs are touchy. Share of the real places covered after 800 rounds with four clouds, middle of 6 runs:

| Setting | Result |
| --- | --- |
| 0.0003 | 59%, still on its way |
| 0.001 | 53%, still on its way |
| **0.003 (chosen)** | 97%, but 54% in the worst run |
| 0.01 | 81%, and nothing at all in the worst run |
| 0.03 | falls apart in every run |

**Decision.** 0.003. The space between too slow and falling apart is much narrower than in the other lessons.

### 3. Should the detective study more often?

A better detective gives better advice, up to a point. Real places covered after 800 rounds, middle of 6 runs, and the worst run:

| Setting | Result |
| --- | --- |
| **1 lesson a round (chosen)** | 97%, worst 54% |
| 3 lessons a round | 97%, worst 91% |
| 5 lessons a round | 97%, worst 89% |

**Decision.** 3 is steadier. The lesson starts with 1, because it is faster on a phone and shows more of the struggle.

### 4. Why dots and not faces?

The networks that make faces have millions of weights and train for days. With dots, both networks have about 700 weights each, and you can see everything at once: what is real, what is fake, and what the detective thinks everywhere.

The shapes are not equally hard. After 800 rounds, the middle of 6 forgers reached 97% of the four clouds, 64% of the heart, 59% of the spiral and 44% of the two moons.

**Decision.** Dots. The struggle between the two networks is the same, and it fits on a phone.

## From noise to picture

### 1. How many turns?

The number of turns changes nothing in the training, only how new dots are made. A heart after 800 corrections, middle of 6 runs:

| Setting | Result |
| --- | --- |
| 1 turn | 3%, all in one heap |
| 3 turns | 68% |
| **10 turns (chosen)** | 73% |
| 30 turns | 68%, three times the work |

**Decision.** 10. A single turn fails, and beyond ten nothing is won with so small a network.

### 2. Which learning rate?

One network with one clear task is forgiving. A heart after 800 corrections, middle of 6 runs:

| Setting | Result |
| --- | --- |
| 0.0003 | 33%, still on its way |
| 0.001 | 51%, still on its way |
| **0.003 (chosen)** | 73% |
| 0.01 | 72% |
| 0.03 | 69% |

**Decision.** 0.003. Unlike in Forger and detective, ten times as much still works.

### 3. Noise, or a forger and a detective?

Both lessons can copy the same shapes. This is the worst of 6 runs of each after 800 rounds or corrections, because the worst run is the one that disappoints.

| Setting | Result |
| --- | --- |
| Heart, forger | 32% |
| Heart, noise | 75% |
| Two moons, forger | 18% |
| Two moons, noise | 67% |
| Spiral, forger | 25% |
| Spiral, noise | 69% |

**Decision.** Noise is steadier. The forger is quicker once it is trained, because it needs a single turn.

## Cutting text into pieces

### 1. How many joins are worth it?

Pieces for each word in two English sentences it had not seen:

| Setting | Result |
| --- | --- |
| No joins, only letters | 4.77 pieces, 26 on the list |
| 20 joins | 3.23 pieces, 46 on the list |
| 50 joins | 2.59 pieces, 76 on the list |
| **100 joins (chosen)** | 1.77 pieces, 126 on the list |

**Decision.** 100. After 120 joins no pair in this short text turns up twice, so there is nothing left to join. With a large text it goes on for tens of thousands.

### 2. What does another language cost?

After 100 joins on English, an English word takes 1.77 pieces and a Spanish one 3.80. Learned from Spanish it is the other way round: 2.05 for Spanish and 3.86 for English.

**Decision.** Neither language is harder. The pieces simply fit what they were made from. Whoever chooses the texts decides who pays.

### 3. Where is the learning?

There is no network and no error here, only counting and joining. It is done once, before the model itself is trained, and then never changed.

**Decision.** Not everything in a chatbot is a neural network. Simple steps like this one decide what the network gets to see.

## The next word

### 1. How far back must it look?

Eight capitals were in the training sentences. How many it knows after 300 corrections, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 1 word back | none |
| 2 words back | 8 of 8 |
| **3 words back (chosen)** | 8 of 8 |
| 5 words back | 8 of 8 |

**Decision.** 3. With one word it sees only "is", and that says nothing about the country. Two are enough for this fact, three make its sentences smoother.

### 2. How much room do the facts need?

Capitals it knows after 300 corrections, middle of 10 runs:

| Setting | Result |
| --- | --- |
| 4 units | none |
| 8 units | 5 of 8 |
| **24 units (chosen)** | 8 of 8 |
| 48 units | 8 of 8 |

**Decision.** 24. With 8 units the sentences already sound right, while some facts are wrong. How it sounds tells you nothing about what it knows.

### 3. What does the heat do?

The same trained model was asked four times to go on from "the".

At 0 it wrote the same sentence four times. At 1 it wrote sensible sentences such as "the capital of peru is lima". At 2 it wrote things like "the capital of peru is purrs".

**Decision.** About 0.5 to 1. For facts keep it low, for stories turn it up. The knowledge is the same at any heat. Only the daring changes.

### 4. Can more training stop it from inventing?

After 300 and after 600 corrections it knows all eight real capitals. In both cases its first choice for Atlantis is a real city, with a chance around 16%. That is less sure than for real countries, where it is around 80%.

**Decision.** No. More reading cannot supply a fact that does not exist. A low chance is a hint, but the sentence it writes does not show it. That is why the next lesson lets it look things up.

## Looking things up

### 1. Same words, or same meaning?

Twelve questions, two notes fetched, and answering "I do not know" allowed:

| Setting | Result |
| --- | --- |
| Same words | 8 of 12 |
| **Same meaning (chosen)** | 12 of 12 |

**Decision.** Same meaning. People seldom ask in the very words of the note.

### 2. What if the library has no answer?

Two of the twelve questions, about a cinema and a lake, are not covered by any note:

| Setting | Result |
| --- | --- |
| Answer anyway | 10 of 12, and 2 confident mistakes |
| **Say "I do not know" (chosen)** | 12 of 12, no mistakes |

**Decision.** Let it say that it does not know. The lesson starts with the other choice, so that you see the damage first.

### 3. How many notes should it fetch?

Searching by the same words, with "I do not know" allowed. The number of words is what has to be read for each question:

| Setting | Result |
| --- | --- |
| 1 note | 6 of 12, 10 words to read |
| **2 notes (chosen)** | 8 of 12, 19 words |
| 3 notes | 8 of 12, 29 words |
| 5 notes | 8 of 12, 47 words |

**Decision.** 2. When the search is good, one note is enough. When it is weaker, a second one saves the day. After that you only read more.

### 4. What is simplified here?

There is no real language model in this lesson. Once the right note has been fetched, the answer counts as right, and the note itself is shown. A real model can still misread a note.

The groups of words with the same meaning were written by hand. Real systems learn them from text.

**Decision.** The search is real and works on your own notes too. The writing of the answer is left out, because the search decides most of the success.

## An agent with tools

### 1. How much must it keep in mind?

The 8 goals need up to three prices at once. With both tools and up to 6 turns for each goal:

| Setting | Result |
| --- | --- |
| 1 result | 3 of 8, the rest in circles |
| 2 results | 6 of 8 |
| **3 results (chosen)** | 8 of 8 |

**Decision.** 3 would be right. The lesson starts with 2, so that the first goals go well and you see it stumble over breakfast.

### 2. What is each tool worth?

With memory for 3 results. Where luck plays a part, the average of 20 runs:

| Setting | Result |
| --- | --- |
| **Both tools (chosen)** | 100% |
| Price list only | 25% |
| Calculator only | 6% |
| No tools | 0% |

**Decision.** Both. Without the price list the calculator only makes wrong answers look exact.

### 3. Do more turns help?

With memory for 2 results. With 3 turns it reaches 3 goals, with 6 turns 6 goals, and with 10 turns still 6. The two it misses need three prices, and it goes in circles however long you let it.

**Decision.** A limit of 6. More turns help only if it is making progress. If it is stuck, they only cost more.

### 4. What is simplified here?

The thinking is a handful of rules, and the price list never fails. A real agent has a language model for its thinking. It can pick the wrong tool, misread a result, or believe it has finished when it has not.

**Decision.** Simple rules, so that every failure has one clear cause. Tools, memory, limits and the loop are the same in real agents.
