# Plan: an app for learning how AI learns

The Hanoi screen in `app/` is lesson one. The idea is an app where someone picks a
problem, picks a model, changes the settings, and watches what that does to learning.
Nothing here is built yet beyond lesson one. This file records the direction.

## What every lesson has

1. **A problem you can watch.** The learner's attempts play on screen, failures included,
   at any speed.
2. **A model you can swap.** The same problem with different models, so the effect of the
   choice is visible.
3. **Settings you can change** (hyperparameters), each explained in one plain sentence.
4. **A fair comparison.** Same random start, one change, results side by side.
5. **"Show me the real code."** The same model written in TensorFlow or PyTorch, to copy
   into a real project.

## Lessons, in order

| Lesson | Problem | What it teaches |
| --- | --- | --- |
| 1 (built) | Tower of Hanoi | Reinforcement learning, exploration, why a small model generalises and a big one memorises |
| 2 | Hanoi with other models | Table only, plain dense network (the old DQN), GRU, and the note-passing network, side by side |
| 3 | Other puzzles (river crossing, sliding tiles, a grid maze) | The same learner on a new problem, and where it stops working |
| 4 | Handwritten digits | Convolution (CNN): filters, feature maps, what each layer sees |
| 5 | Spoken digits or letters | Sequences (RNN): memory over time |
| 6 | Next-letter prediction on short text | Language models in miniature |

## How the code is laid out for this

- `app/core/hanoi.js` is the only file that knows Tower of Hanoi. A new puzzle is a new
  file with the same five things: `symbols`, `moves`, `start`, `scramble`, `isSolved`, `play`.
- `app/core/learner.js` knows nothing about the puzzle. A different network is passed in
  with `createNetwork`. It needs `ranked`, `learn` and `shakeUp`.
- `app/useTrainer.js` turns a learner into something that can be played, paused and replayed.
- `app/App.js` is the screen.
- `scalable/` is the same learner in Python.

## Open questions

- Lessons 4 to 6 need more arithmetic than the Hanoi learner. Plain JavaScript may be fast
  enough for 28x28 digits on a phone, but this has not been measured. TensorFlow.js is the
  fallback.
- Digit and sound lessons need small datasets shipped with the app.
- The puzzle interface assumes a position is a list of symbols read in a fixed order. That
  fits Hanoi well. Other puzzles may need a different way of reading the position.
