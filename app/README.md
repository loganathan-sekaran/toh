# Watch it learn (React Native app)

Two lessons. In "Puzzles" a small model learns Tower of Hanoi (1 disc up to 8) or the
farmer's river crossing by reinforcement learning, and you watch every attempt. In
"Digits" a model learns to read handwritten digits from labelled examples. One codebase for Android, iOS and the web, built with Expo.

## Run it

```bash
cd app
npm install
npx expo start        # then scan the QR code with the Expo Go app on your phone
npm run web           # or open it in a browser
npm test              # checks the rules, the maths and that learning works
npm run page          # builds a self-contained web page in dist/page/
```

Only the web build has been run and tested so far. The Android bundle compiles
(`npx expo export --platform android`), but the app has not been run on a device yet.

A run that has not finished after 300 attempts is stopped, and attempts older than the
last 60 keep their moves but drop the practice and study details, to save memory.

## Files

- `core/hanoi.js`, `core/river.js`: the rules of each puzzle.
- `core/digits.js`, `useDigits.js`, `DigitsLesson.js`: the digits lesson (models, training
  with look-back, screen). `core/digits-data.json` holds the pictures.
- `design-notes.js`, `DesignNotes.js`: the step-by-step reasoning behind each example, and
  the guide that shows it. `npm run notes` writes it to `docs/DESIGN_NOTES.md`.
- `scripts/measure-hanoi.js`, `measure-river.js`, `measure-digits.js`: re-measure the
  numbers quoted in the reasoning.
- `setting-values.js`: the values each slider offers.
- `ui.js`: buttons, sliders, colours and styles shared by the lessons.
- `games.js`: everything else the app needs to know about a puzzle (sizes, the words for
  its moves, how to mark it). Add a puzzle here.
- `boards.js`: the picture of each puzzle.
- `core/models.js`: the models you can pick in the app (note reader, dense network, lookup
  table). Add a model here.
- `core/learner.js`: the reinforcement learner (Q-learning notebook plus a small network).
  Plain JavaScript, no dependencies, about 450 lines.
- `useTrainer.js`: turns a run into a timeline of rounds (try, practise, study) that can be
  played, paused and stepped forwards or backwards.
- `App.js`: the screen.

See `../docs/LEARNING_APP_PLAN.md` for where this is going.
