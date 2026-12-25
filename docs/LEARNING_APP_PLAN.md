# Plan: an app for learning how AI learns

The Hanoi screen in `app/` is lesson one. The idea is an app where someone picks a
problem, picks a model, changes the settings, and watches what that does to learning.
Lessons 1 to 4 are built, as the table below says. This file records the direction for the
rest.

## What every lesson has

Every lesson is reached from the home screen and uses the same full-screen frame with tabs
(`app/Shell.js`). It opens on a narrated, animated introduction to its ideas
(`app/concepts.js`).

1. **A problem you can watch.** The learner's attempts play on screen, failures included,
   at any speed.
2. **A model you can swap.** The same problem with different models, so the effect of the
   choice is visible.
3. **Settings you can change** (hyperparameters), each explained in one plain sentence.
4. **A fair comparison.** Same random start, one change, results side by side.
5. **The reasoning.** Why this network and these settings: what was tried, what was
   measured, what was decided. Built for lessons 1, 3 and 4 (see `DESIGN_NOTES.md`).
6. **"Show me the real code."** The same model written in TensorFlow or PyTorch, to copy
   into a real project.

## Lessons, in order

| Lesson | Problem | What it teaches |
| --- | --- | --- |
| 1 (built) | Tower of Hanoi | Reinforcement learning, exploration, why a small model generalises and a big one memorises |
| 2 (built, without the GRU) | Memoriser versus rule-finder | The same puzzle with a table, a plain dense network in the spirit of the old DQN, a GRU and the note-passing network, side by side. Each is then tested on new positions and bigger sizes, to show which ones memorised and which found the concept. Like chess opening preparation against real understanding. |
| 3 (river crossing built) | Other puzzles (river crossing, sliding tiles, a grid maze) | The same learner on a new problem, and where it stops working. On the fixed-size river crossing the memorising models win. |
| 4 (built) | Handwritten digits | Supervised learning and convolution (CNN): filters, feature maps, pooling, and what happens when the picture moves. Compared with a dense network and a nearest-example memory. |
| 5 | Spoken digits or letters | Sequences (RNN): memory over time |
| 6 | Next-letter prediction on short text | Language models in miniature |

## Seeing inside the model

Lesson one already shows each failed attempt as three stages that can be stepped forwards
and backwards: the try, the practice (cost of every move and the notebook's ratings), and
the study (one position it gets wrong, the blame traced back disc by disc, and the weights
that changed). Still to do:

- Step through a single correction. The weight picture shows the total of one study
  session, which is 40 small corrections.
- The same views for other models, so a dense layer, a GRU and a convolution each have a
  picture.
- A loss curve and an "agreement with practice" curve over attempts.

## How the code is laid out for this

- `app/core/hanoi.js` and `app/core/river.js` hold the rules of each puzzle: `symbols`,
  `moves`, `start`, `scramble`, `isSolved`, `play`. `app/games.js` adds the words and the
  marking for each puzzle, and `app/boards.js` its picture. A new puzzle also needs an entry on the home screen (`app/Shell.js`) and its ideas
  (`app/concepts.js`).
- `app/core/learner.js` knows nothing about the puzzle. A different network is passed in
  with `createNetwork`. It needs `ranked`, `learn` and `shakeUp`.
- `app/core/models.js` lists the models the app offers. A new model is a class with those
  three methods and an entry in `MODELS`.
- `app/useTrainer.js` turns a learner into something that can be played, paused and replayed.
- `app/Shell.js` is the home screen and the frame of every lesson. `app/App.js` holds the
  puzzle lesson, which knows no puzzle by name, and `app/DigitsLesson.js` the digits lesson.
- `scalable/` is the same learner in Python.

## Open questions

- Plain JavaScript was fast enough for the digits lesson at 8x8 pixels (600 corrections in
  about 3 seconds on a desktop browser at top speed). Larger pictures such as 28x28 MNIST
  have not been measured, and TensorFlow.js is the fallback.
- The sound lesson needs a small dataset shipped with the app, as the digits lesson has.
- The puzzle interface assumes a position is a list of symbols read in a fixed order. That
  fits Hanoi well. Other puzzles may need a different way of reading the position.
