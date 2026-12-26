# AI Tutor (React Native app)

A home screen lists the lessons: Tower of Hanoi and the farmer's river crossing
(reinforcement learning), and handwritten digits (supervised learning). A lesson fills the
screen. It opens on "Ideas", a narrated and animated introduction to the concepts it uses,
and has tabs for watching it train, looking inside the model, testing it, the reasoning
behind its design, and its settings. One codebase for Android, iOS and the web, built with Expo.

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
- `Shell.js`: the home screen and the full-screen frame with tabs that every lesson uses.
- `concepts.js`, `Concepts.js`: the ideas each lesson introduces, and the narrated walk
  through them (voice by `expo-speech`, with the same words as captions).
- `practice.js`, `Practice.js`: the Quiz tab. Questions with an explanation for every
  choice, mixed afresh each round, some with new numbers each time.
- `Scores.js`: the Scores tab. For digits: accuracy on training, unseen and moved pictures,
  the error over time, a confusion table and a plain-language diagnosis
  (`evaluate` and `diagnose` in `core/digits.js`). For puzzles: attempts solved, solved
  in the fewest moves, and agreement with practice.
- `assets/lessons/*.png`, `scripts/make_pictures.py`: the lesson pictures and the Blender
  script that renders them (`Blender -b --factory-startup -P scripts/make_pictures.py -- out`),
  followed by `python3 scripts/trim_pictures.py out` (needs Pillow) to crop and size
  them.
- `scripts/make_mascots.py`, `scripts/make_app_icon.py`, `Mascot.js`: the mascot, rendered in
  Blender, made into the app icon (`python3 scripts/make_app_icon.py RENDER_DIR graduate`) and
  shown inside the app.
- `Settings.js`, `narrator.js`, `core/voices.js`, `store.js`: theme, the tutor's voice and its
  speed, and what the app remembers between visits.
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
- `App.js`: the app root and the puzzle lesson.

See `../docs/LEARNING_APP_PLAN.md` for where this is going.
