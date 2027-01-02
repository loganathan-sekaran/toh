---
name: tiny-models-js
description: Train small, real machine learning models in plain JavaScript, in a web page, in a phone app or in Node, without any library, to show how they learn. Use for interactive explainers and lessons about AI, for demos that must run offline, and to find settings and numbers that can be quoted honestly.
---

# Small models that really learn, in plain JavaScript

People understand a model when they see it learn, and when it goes wrong as the text says. That needs no server and no
library: two numbers in, a few hundred weights, and dots on a square.

| File in `assets/` | What it is |
|---|---|
| `nn.js` | A dense network of any shape: `new Net([2, 8, 1], { output: 'yes' }, random)`, `forward`, `learn(batch, rate)`, with Adam |
| `boundary.js` | Two groups of dots in four patterns, and a network that finds the border |
| `tree.js` | A decision tree and a small forest, with wrong labels in the data if wanted |
| `gan.js` | Two rivals: one makes fakes, the other finds them. Seven shapes to copy |
| `diffusion.js` | A network that takes noise away and so makes new dots |
| `measure.js` | Runs one setting several times and gives the middle, the lowest and the highest result |
| `walk.js` | Shows one correction of any model part by part, and makes the step only at the end |
| `columns.js` | Where the nodes of a network stand in a drawing, and `tight`, which finds what is cramped on a small screen |

Every model has the same form, so one screen can show them all: made with `(settings, seed)`, learns with `step()`, answers with
`scores()`, and has `finished` when there is nothing left to do.

## How to go about it

1. **Try it in Node first**, with a throw-away script. If it does not learn in 1,000 steps there, no screen will save it.
2. **Fix the luck.** All chance comes from a seeded generator. The same seed gives the same run, in tests as well.
3. **Measure before you write.** `measure.js` with 11 or more runs. Quote the middle, and say how bad the worst one was. A setting
   that is best in the middle and terrible in the worst run is not the best one.
4. **Let it fail on purpose.** Offer settings that go wrong: a learning rate that is too high, too few units, one single turn. The
   text says why, and the learner can see it.
5. **Diagnose for the learner**: from the scores, say what is happening in plain words (learns by heart, too simple, still on its
   way) and what to change.
6. **Keep the screen alive.** Do steps in small portions with a clock: stop after 90 ms and go on in the next frame. Rest as long
   as it worked, so that a slow phone can still react to a finger.
7. **Work things out once** for each step, not for each drawing.

## Test that it learns

One test for each claim of the text: better than at the start, better than guessing, fails where the text says it fails, the same
run for the same seed. A model that is watched part by part has to end up exactly like one that is not: run both and compare. For the network itself, compare every slope with a numerical one. Use the middle of several seeds, or the
test will fail one day by bad luck.

## Things that surprised us

- To go back in a training, save the model and the state of its random numbers now and then, and make the steps from there again. It comes out
  exactly the same, needs little memory, and training can go on from any step.
- Advice on what went wrong sounds convincing whether it is true or not. Measure it: train with random settings, follow the advice, test both models. "Stop earlier" for
  overfitting made small models worse four times out of five, while "train for longer" after a curve that was still rising almost never did.
- Compare models on one test that does not depend on their seed or settings, and call a difference below one standard error "about the same".
- Ask the untrained model the same few questions as the trained one, and show both answers side by side. It says more than a score.
- Adam's very first step is the learning rate times 1 or -1, whatever the gradient was. That makes a worked example easy to check.
- Compare two settings only with the same seed, and only when neither changes the data. For many small models the standard settings turn out to be
  hard to beat: try all mixes by script before you promise a learner that there is room.
- A single turn of a diffusion model puts everything into one heap in the middle. Ten turns are enough for dots.
- A GAN whose detective learns three times in each round is steadier than one with equal turns.
- A tree cannot find a first cut for the XOR pattern: every cut leaves both halves as mixed as before.
- With one wrong label in ten, seven questions beat forty: 95 against 88 percent on new dots.
- A line that moves is not an explanation. A beginner asked for the model itself first: what goes in, what comes out, what the error is, how it
  goes back, what the learning rate does. Give each term a page of its own with a drawing in which only that part is lit, and train after that.
- Show the first corrections in parts (input, weight, output, error, blame, average over all examples, change), one at a time, with the sums
  written out. Work the shown sums out from the rounded numbers, or they do not add up for somebody who checks them.
- Before even that comes what the model is and what it is for. See "Explain the thing before you show it at work" in `teaching-lessons`.
- Keep the network in view during the whole training, not only its result. What worked: at most five units of a layer, always the same ones; one
  example that is wrong at the start, followed to the end; line width for the size of a weight, one colour each for plus, minus, the way back and what
  just changed; the result small beside it, and the curve so far.
- Separate the model from its explanation: a function that reads the model and says what to draw and to say, and a walker that shows this part by
  part and makes the step only at the end. Then a test can prove that a watched model learns exactly what an unwatched one does.
- One correction can move the followed example the wrong way, because the rest of the batch counts too. Say so when it happens.
- Say it too when a model has no error, no backpropagation or no learning rate, and what takes its place.
