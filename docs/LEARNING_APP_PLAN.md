# Plan: an app for learning how AI learns

The Hanoi screen in `app/` is lesson one. The idea is an app where someone picks a
problem, picks a model, changes the settings, and watches what that does to learning.
The table below says what is built. This file records the direction for the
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
   measured, what was decided (see `DESIGN_NOTES.md`).
6. **"Show me the real code."** The same model written in TensorFlow or PyTorch, to copy
   into a real project.

## Lessons, in order

The path runs from simple to complex. `app/path.js` holds the levels.

| Level | Lessons |
| --- | --- |
| Start here | The basics (built), Which network when? (built) |
| 1 First models | One neuron: house prices (built), Decision boundaries and XOR (built), Three kinds of flower (built), Finding groups with k-means (built) |
| 2 Pictures | Handwritten digits (built), Squeeze and rebuild (autoencoder, built) |
| 3 Language | Next letter (recurrent network, built), Word meanings (embeddings, built), Happy or sad? (text classification, built), Where to look (attention, built) |
| 4 Learning by doing | Maze (Q-learning, built), River crossing (built), Tower of Hanoi (built) |
| 5 Making new things | Forger and detective (GAN, built) |
| 6 How chatbots work | Tokens, the next word and temperature, looking things up (RAG), agents (all built) |

Beside the path is the Lab (built), where a learner makes a use case of their own (their own
drawings, sentences or maze) and is led step by step to a working model.

## Keeping learners going

The home screen shows the overall progress, the days in a row, the badges and the bookmarks.
A lesson is half its ideas and half its quiz. A day counts when an idea walk, a quiz or a
training is finished, and one missed day in seven is forgiven. Points stand for effort, never for
ability, and nothing pays twice on one day, so repeating an easy quiz brings nothing. The daily
mix brings back what was missed. There are no leagues against others: they need accounts, and
they draw attention away from learning. The daily reminder is off until the learner turns it on, skips days that
already had some learning, and ends by itself after two weeks away.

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
