---
name: persona-walk
description: Test an app the way different people would use it, by driving its web build in a real browser as each persona, checking every screen for layout and text faults, and reading the results as that person. Use when somebody asks to test usability, to test everything automatically, to check all screens, or to try an app as a beginner, a child, an expert or somebody with a small phone.
---

# Walk through an app as different people

Unit tests say that the parts work. They do not see a button under a bar, a cut title, a word nobody explained or a
way through the app that is wrong for a beginner. This does, in two passes.

## Pass 1: the machine walks

1. Build the web version of the app and serve it (`scripts/serve.js DIR PORT`). Expo: `npx expo export --platform web`.
2. Describe the personas in a file like `assets/personas.json`: what is stored about each of them (`storage`), the size of
   their screen, and how many taps they make. Take different ages, knowledge, screen sizes, and one with large text.
3. `node scripts/walk.js http://localhost:8201 personas.json OUT_DIR` opens the app as each of them, taps through it like a
   person, and on every screen looks for: exceptions and console errors, broken pictures, odd texts (`undefined`, `NaN`,
   `[object`), cut or overlapping texts, things off the side, controls that something covers, and targets too small to hit.
   It writes `faults.json` and a screenshot of each new fault.
4. For flows that need knowledge (answering a quiz, dragging into an order), write a short script of your own with
   `open`, `audit` and `tapAll` from `scripts/walk.js`. Read the right answers from the app's own data.

Then sort every finding: a fault of the app, or of the tester? Do it once by hand before you report it. Typical faults of
the tester: a check 200 ms after a drag, while things still move, and an animation that covers a button for a moment.

## Pass 2: you read as that person

Go through the texts in the order in which this person meets them, and write down for each persona:

- The first word that was not explained before. A script can list them: the terms, and the first place where each is used.
- Anything that says what they know already, or treats them as somebody else.
- Anything that points to a place that they cannot reach, or that comes later.
- Where they would stop, and why.
- Whether the examples fit their life and their part of the world.
- On each new screen, their first thought, in their own words: "What is this? Why am I seeing it? Where does it come from? What do I do now?" A screen that
  works perfectly can fail here. A picture that learned beautifully was still "coming from nowhere" for a beginner, and no script had said so.
- What is said while something moves: can it be read in that time?

Useful personas: somebody who has never heard of the subject, somebody who knows the field and is bored quickly, a child
who reads slowly, a school pupil, somebody over 60 with large text, somebody who comes back after a week, and somebody who
reads English as a second language.

## Rules

- Every fault that is fixed first gets a test that fails without the fix.
- Fix the cause for all screens, not the one screen that was found.
- Say what was not tested: a browser is not a phone. Touch, sound, speed and the system's own bars need a device.
- An emulator without acceleration is slow, but it finds crashes. Boot it once, open every screen, read the log.
