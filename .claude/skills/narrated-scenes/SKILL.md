---
name: narrated-scenes
description: Illustrate spoken or written text sentence by sentence, with pictures that come in at the very word that names them, in an app, a web page or a slide show. Use for narrated explainers, animated lessons, onboarding tours and storytelling, when plain text with one picture is too dull and a video is too much work or too large.
---

# Pictures that follow the words

A text is cut into sentences. Each sentence has a scene: a list of things on a stage of 100 by 60, each of which comes in at a
word (`on: 'river'`), leaves at a word (`off`), or changes at one (`go: [['raise', { x: 72 }]]`). While a voice reads, the
place in the text moves on, and the scene follows. Without a voice, the time does it: about 14 characters in a second.

    'A threshold turns the score into an answer.': [
      line(50, 30, 80, { tone: 'grey' }), dot(30, 38, 'blue'), dot(70, 22, 'orange'),
      line(50, 30, 36, { id: 'gate', turn: 90, on: 'threshold' }), chip('yes', 80, 50, { on: 'answer' })],

`assets/stage.js` holds the logic without any drawing: cutting sentences, finding cues, what is on the stage at a place in the
text, how one scene flows into the next, and `faults`, which finds mistakes in a scene. `assets/kit.js` has short ways to write
the things: `model` (a picture), `loop` (a film, see the skill blender-films), `chip`, `text`, `bar`, `dot`, `line`, `arrow`,
`panel`, `grid`. Both are plain JavaScript and need nothing else. Only the drawing has to be written for your platform.

## Rules that make scenes good

- One scene for each sentence, one thought for each scene, and seldom more than four things on the stage.
- A thing comes in at its word, not before. What the sentence is about is there from the start if its first word is about it.
- The same thing in the next scene keeps its name (`id`), so that it moves over instead of coming in again.
- Something is always to be seen. The old scene stays until the first thing of the new one comes in.
- Show, do not write: a word on a chip only where the word itself is the point, such as a new term, a number or a label.
- A cross on top of a thing means "not". A question mark means "not known". Keep such signs the same everywhere.
- Give people without a voice, with a screen reader or with less motion the same content.

## Test it

- Every sentence of the text has a scene, and every scene has its sentence. Key the scenes by the sentence itself: when somebody
  changes the text, the test says at once that the scene no longer fits.
- `faults(scene, sentence, known)` for all: cues that are not in the sentence, pictures that do not exist, things off the stage,
  nothing left at the end. No two things with one name in a scene.
- Then look at all of them: draw 60 scenes on one page, half way and at the end, light and dark, and take one screenshot. An
  hour of clicking becomes a minute of looking.
