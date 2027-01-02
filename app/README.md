# Easy Learn AI (React Native app)

The home screen is a path of levels, from "The basics" to more advanced lessons. A lesson
fills the screen. It opens on "Ideas", a narrated and animated introduction to the concepts
it uses, and has tabs for watching a small model train, its scores, a quiz, and the reasoning
behind its design with its settings. One codebase for Android, iOS and the web, built with Expo.

## Run it

```bash
cd app
npm install
npx expo start        # then scan the QR code with the Expo Go app on your phone
npm run web           # or open it in a browser
npm test              # checks the rules, the maths and that learning works
npm run page          # builds a self-contained web page in dist/page/
```

Automated checks run on the web build. Android builds have been installed by hand.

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
- `path.js`, `Home.js`: the levels, which lesson is on which, and the home screen.
- `challenge.js`, `core/stars.js`: the challenge quiz of each lesson (five harder questions, double
  points, a score of its own), and the stars of a lesson: one for more than a third right, two for more
  than two thirds, three for all. The next lesson on the way opens when a lesson has the stars chosen
  under Settings, Goals (one unless changed; "All open" takes the locks away).
- `core/flow.js`, `core/owed.js`, `useOwed.js`: the order inside a lesson (the lesson, the training of its model, the quiz, the labs,
  the deep dive), and what a lesson asks for besides its quiz before the next one opens: its model trained to the end once, or two
  stars in one lab. A lesson opens on a menu of these steps, and its title brings the menu back.
- The lessons on the home screen are a path drawn as a small neural network (`Neuron`, `Wire` and
  `LevelPath` in `Home.js`): a lesson is a neuron, the wire to the next one lights up when it is done,
  and each level begins with its emblem. The lock, the stars, the challenge flag and the eight emblems
  are made by `scripts/make_pictures.py` like the other small pictures.
- Backup: `core/backup.js` packs everything the app remembers into one text, `store.js` restores it,
  `backupFile.js` hands it over as a file. `core/drive.js` keeps it in the app's own folder in Google
  Drive (the only permission asked for is `drive.appdata`), `google.js` signs in, and `driveSync.js`
  saves by itself a while after something changed, never over a backup that another device wrote
  since. The pages Google wants for the sign-in screen are in `../firebase`.
- `Pager.js`, `core/pages.js`: pages side by side in place of one long page to scroll: tabs at the top,
  arrows and dots at the bottom, a swipe to the side. The home screen and Settings use it.
- `Shell.js`: the full-screen frame with tabs that every lesson uses.
- `lessons/`: one file per lesson with everything it says and every setting (ideas, quiz,
  measures, design notes), and one `*-picture.js` with its picture. `TrainLesson.js` is the
  screen they share and `useSim.js` runs their models. To add a lesson: a model in `core/`,
  these two files, an entry in `lessons/index.js` and `lessons/pictures.js`, and a card
  picture in `Home.js`. The tests then check it.
- `Begin.js`, `core/begin.js`: the model before its first training and after it: what it will learn, a few questions that it
  cannot answer yet, where its numbers begin, the real first correction of one weight, and afterwards the same questions side by side.
- `core/tune.js`, `useTune.js`: settings of one's own, compared with the standard ones of the same luck, and the way back to them.
  Which lessons leave room comes from `scripts/measure-room.js` and `scripts/measure-room-own.js`.
- `Models.js`: the trained models of a lesson side by side. `core/exam.js` is the test that all of them get (an accuracy and an error for each
  lesson), `core/kept.js` keeps and compares them (settings and luck, not weights: the same model comes out again), `core/advice.js` says what
  may have gone wrong and what to change, and `core/length.js` adds the training length (epochs) and the batch size to the settings.
  `scripts/measure-advice.js` measures how often the advice helps.
- `Shares.js`, `core/shares.js`: how the examples of one correction come together in one weight: the share of each, their sum, the division, the step.
- `PlayerBar.js`, `core/rewind.js`: the controls of every training (to the beginning, back, play, on, and a line to go to any step), and
  how a model gets back to an earlier step: it is saved now and then, and the steps from there are made again with the same random numbers.
- `Meet.js`, `meet/`: the explanation of a model in front of its first training: what it is, what it is for (`meet/first.js`), input, what it learns, output, right answer,
  error, how that goes back, learning rate, one round. `meet/models.js` has the words and drawings, `Diagram.js` and
  `core/diagram.js` draw them. One neuron has its own in `lessons/line-model.js` and `lessons/line-picture.js`, and shows its first
  two corrections part by part.
- `AtWork.js`, `core/atwork.js`, `core/walk.js`, `core/columns.js`: the model at work while it trains. For each model `core/atwork.js`
  says what is on its nodes and lines, and what there is to say about each part of a correction. One example is followed from the first
  correction to the last. `core/walk.js` goes through a correction part by part, `core/columns.js` places it, `AtWork.js` draws it.
- `scripts/Review.js`: all of that on a web page of its own, to be looked at before it goes into the app.
- `core/line.js`, `core/boundary.js`, `core/flowers.js`, `core/clusters.js`, `core/squeeze.js`,
  `core/maze.js`, `core/gan.js`, `core/letters.js`, `core/meanings.js`, `core/mood.js`,
  `core/attention.js`, `core/tokens.js`, `core/nextword.js`, `core/rag.js`, `core/agent.js`: the
  models of those lessons. `core/nn.js` is the small dense network they share.
- `Lab.js`, `core/lab.js`: the Lab, where a learner makes a use case of their own from drawings,
  sentences or a maze, in seven guided steps.
- `scripts/measure-lessons.js`: re-measures the numbers in those lessons' design notes.
- `Plot.js`: draws dots, lines and coloured regions.
- `concepts.js`, `Concepts.js`: the ideas each lesson introduces, and the narrated walk
  through them (voice by `expo-speech`, with the same words as captions).
- `practice.js`, `Practice.js`: the Quiz tab. Questions with an explanation for every
  choice, mixed afresh each round, some with new numbers each time.
- `Scores.js`: the Scores tab. For digits: accuracy on training, unseen and moved pictures,
  the error over time, a confusion matrix and a plain-language diagnosis
  (`evaluate` and `diagnose` in `core/digits.js`). For puzzles: attempts solved, solved
  in the fewest moves, and agreement with practice.
- `core/chess.js`: the rules of chess, checked against known counts of positions. `core/chess-learner.js`:
  the player that learns from its own games. `scripts/train_chess.js` trains the stronger players of the
  Play tab (`core/chess-trained.json`) with the same code. `ChessBoard.js` draws the board.
- `useAwake.js`: keeps the screen on while the app is open, unless Settings lets it sleep
- `sounds.js`, `assets/sounds/`, `scripts/make_sounds.py`: music and sound effects, when each is played, and
  the script that makes them from scratch (needs numpy and ffmpeg).
- `core/profiles.js`, `store.js`: profiles for several people on one device, each with values of their
  own. `Profiles.js` is the screen, `Avatar.js` and `photo.js` the pictures.
- `core/themes.js`: the ten base themes, and how all colours of the app follow from the seven a
  person can choose, so that text can always be read. `Themes.js` is the screen for them.
- `classes/`: `stages.js` has the question everybody answers at the first start: which stage of life the learner
  is in. Children give their age, never a class or a grade, because those differ between countries. Grown-ups
  say what they know already, and the lessons on that move to the page Extra. Then the five levels of knowledge
  about AI, and, for children, what each age gets (kept as `kg` to `12`, which nobody sees). `index.js` holds the way through the
  lessons, the starting test and the keys (`maze@7` is the maze for class 7). `easy.js` has the
  simple words for KG to 5, `school.js` a lesson with the maths of each class, and `deeper.js`
  one more idea per lesson for classes 9 to 12. `Welcome.js` asks for all of this on the first start.
- `scripts/make_pictures.py`: the props (one for each lesson, and rewards such as the chest and
  the trophy), the badges and the tab icons, rendered in Blender. With `--moving` every prop is
  rendered as a loop of 24 pictures. `scripts/trim_pictures.py` (needs Pillow) turns them into the
  films in `assets/props/`, and `Prop.js` plays them.
- `scripts/make_professor.py`, `scripts/make_app_icon.py`, `Mascot.js`: Professor Pico, the
  tutor, in eleven moving poses, rendered in Blender, made into the app icon and short films (`python3 scripts/make_app_icon.py RENDER_DIR pointer`) and
  shown inside the app. `make_mascots.py` keeps the ideas that led to him.
- `core/journey.js`, `useJourney.js`: progress, the daily streak with its rest days, points,
  ranks, badges, bookmarks, the questions to ask again and which reminders are due.
  `DailyMix.js` is the daily quiz from all lessons. `Motion.js` holds the opening when the app
  starts and the movements between screens. `Progress.js` is the progress screen, `Celebrate.js` the message for a new
  badge, `Medal.js` the pictures of the badges, `reminders.js` the notifications (planned on the
  device, nothing goes over the internet; `reminders.web.js` stands in on the web).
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

## The stage: a scene for every sentence

While Pico reads an idea, `Stage.js` shows the scene of the sentence he is saying. Things come in and
change at the word that names them, also after a pause. The last scene stays until the first thing of the
next one comes in, then leaves to the left, and whatever is in both scenes moves over to its new place. Scenes are in `scenes/`, one file per lesson,
each named by its sentence, and written with the short forms in `scenes/kit.js`. An idea keeps its old
picture until all its sentences have a scene. `test/stage.test.js` checks that every cue is a word of
its sentence, that the models exist, and that finished lessons have no gaps.

Between two ideas the view moves up like a new page. Arrows and lines are drawn, things that stand
have a shadow and small habits of their own (`HABITS` in `Stage.js`), and films show an idea at work.

The models and the films are made in Blender:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/make_models.py -- OUT [name ...]
    python3 scripts/trim_models.py OUT
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/make_films.py -- FILMS [name ...] [--peek]
    python3 scripts/trim_films.py FILMS

Without a Mac at hand, `pip install bpy` gives Blender as a module for Python, and `python make_films.py -- FILMS [name ...]`
makes the same films.

`scripts/SceneSheet.js` draws many scenes on one page, to look them over.

## Tests

`npm test` runs both kinds, and both have to pass before a change is merged.

- **The logic** (`test/`, run with node alone by `npm run test:logic`): the models, the lessons' texts and
  questions, points, profiles, themes, the pace of the voice, the scenes. About 98% of those lines.
- **The screens** (`ui-test/`, run with Jest by `npm run test:screens`): the real app is started with
  stand-ins for the phone's voice, sounds, storage and screen (`ui-test/setup.js`), and is used like a
  learner would: the welcome, every lesson and tab, the player, the quiz, settings, themes, profiles,
  progress and the lab. About 88% of the screens' lines.

**The rule.** `npm run check` runs every test and then `scripts/check-coverage.js`. It fails when less than
85% of the lines of the whole app, or less than 85% of the lines a change adds or alters, are run by a
test. The same check runs on every pull request, and `CLAUDE.md` at the top of the repository states it.
`npm run coverage` writes the figures to `coverage/`. `ui-test/player.test.js` holds what the voice
must never do again: read a lesson behind the quiz or behind another lesson, or start by itself.

## The models as 3D shapes

`models3d/` holds every model of the scenes, Professor Pico and the props as `.glb` files, for use in
other projects. The scripts that draw the pictures write them too. See `models3d/README.md`.

## Building the APK

Needs JDK 17 and the Android SDK. Raise `version` and `android.versionCode` in `app.json` first, or
the phone will not install it over the older one.

```
npm ci
npx expo prebuild --platform android --no-install
echo "sdk.dir=/path/to/android-sdk" > android/local.properties
cd android
./gradlew assembleRelease -PreactNativeArchitectures=arm64-v8a -Pexpo.useLegacyPackaging=true
```

This makes the testing version: Settings has a testing mode there that opens every lesson, quiz and lab, and it
is on at first. **The version for learners** has no testing mode, whatever was switched on before. Say so
to both commands that bundle the app, and clear what was bundled before, or the old choice stays in:

```
rm -rf "${TMPDIR:-/tmp}"/metro-* android/app/build/generated/assets
EXPO_PUBLIC_EDITION=learner ./gradlew assembleRelease ...    # the APK, as above
EXPO_PUBLIC_EDITION=learner npx expo export --platform web --clear && node scripts/web-page.js    # the page
```

Both have the same package name, so one is installed over the other and the progress stays.

The APK is then `android/app/build/outputs/apk/release/app-release.apk`. It is for 64-bit phones, and
`useLegacyPackaging` makes the file much smaller. It is signed with the debug key of the Expo
template, which is fine for trying it out but not for a store. The folder `android/` is made afresh
each time and is not kept in the repository.

`preview/` has the page that shows all animations of Professor Pico, and how to make its pictures.
