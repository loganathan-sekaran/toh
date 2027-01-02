---
name: add-lesson
description: Add or change a lesson, an animation, a lab or a class text in the Easy Learn AI app of this repository (app/). Use for any request about its lessons, sections, quizzes, scenes, films, age groups or learning path.
---

# Adding a lesson to Easy Learn AI

Read the general skills beside this one as well: `teaching-lessons` for the texts, `blender-films` for animations,
`narrated-scenes` for the pictures, `tiny-models-js` for models, `coverage-gate` for the rule about tests.

## Two kinds of lesson

- **Ideas, quiz and labs** (nothing is trained): one file in `app/more/`, listed in `more/index.js`. See `more/around.js` for a
  complete one. It holds `course` (key, level, `place`, name, kind, about, pose), `from` (the first class, 0 is age 5), `ideas`,
  `quiz`, `challenge` (five questions), `deeper` (`ten`, `twelve`) and `easy` (`young`, and `small` if `from` is 2 or less).
- **With a model to train**: `core/NAME.js` for the model, `lessons/NAME.js` for words, settings, measures and design notes,
  `lessons/NAME-picture.js` for the drawing, entries in `lessons/index.js` and `lessons/pictures.js`. Its other texts go to
  `classes/easy.js`, `classes/deeper.js`, `challenge.js`, and its first class to `FROM` in `classes/index.js`.

## Every lesson also needs

1. An introduction in `intros.js`: `FULL` (3 to 5 sentences, one of them with "this lesson") and `YOUNG` if it has words for the young.
2. A scene for **every sentence** of all its texts, in `scenes/more/`. The test names the sentences without one.
3. Labs in `labs.js` (only for lessons without a model): four, the first done by hand, the last `hard`.
4. If it is on level 2, 3 or 4 and trains nothing, its key in `ASIDE` of `core/turns.js`.
5. Its key in `LABS_DONE` of `ui-test/app.js`, if it has labs.
6. A picture for the home screen: a film in `assets/props/` and `assets/stills/` made by `scripts/make_pictures.py`, or a `pose` of Pico.
7. `npm run notes` after a change of design notes.
8. With a model: its explanation in `meet/models.js`, shown in front of the first training. Nine pages, one for each `role` (model, input,
   learned, output, truth, error, back, rate, round), 60 to 270 characters each, and a drawing of its parts. Where a model has no such thing,
   the page says what takes its place. Numbers are those of the default settings.
   In front of them stand two pages from `meet/first.js`: what it is, with an example from life, and what it is for, with three uses.
   Words of the trade are explained by `core/words.js` where they come up first.
   `crowded` in `core/diagram.js` names parts that lie on each other.
9. With a model: an entry in `SEE` of `core/atwork.js`, which shows the network itself while it trains: its layers, its lines, one example that
   is followed from the first correction to the last, and a sentence of at most 150 characters for each part. `test/atwork.test.js` checks that
   looking at it changes nothing, that the numbers are the real ones and that nothing is cramped at 288 points. If its own picture is clear when small, add it to `SMALL` in `TrainLesson.js`.
10. A voice for every page: a new tab gets `say`, a function that gives its words (put together in `core/pageWords.js`), and the frame draws the
    speaker button. A page that is no tab uses `ReadPage` of `ReadAloud.js`. For the page to try a model, its title and text go into `TRY`.
11. With a model: an entry in `BEGIN` of `core/begin.js`, shown before and after the training: what it will learn, where its numbers begin
    (zeros, or random, and why), how one of them is moved, and two to four questions that it answers wrongly at first and better afterwards.
    Asking must not draw random numbers from the model. And an entry in `TUNE` of `core/tune.js`: run `node scripts/measure-room.js KEY`
    first. Say `room` only where a change wins, with that change as `better`, and otherwise how many mixes were `tried`.
    Settings that change the task or its data are `fixed`, or an easier task would count as a better model.
12. With a model: it can go back to any step (`core/rewind.js`). For that its random numbers must come from `seededRandom` and be kept in
    `this.random`, and everything that training changes must be a field of the model. A field that never changes, or belongs to the learner,
    goes into `STAYS`. `test/rewind.test.js` goes back and forth in every model. Give `most` where the number of steps depends on the settings.
13. With a model that learns from several examples at once: show where the average comes from. Let it write down the shares of the examples in one weight
    (`core/shares.js`), only while `this.slow` is set, and name its examples in `KINDS`. A result that appears without its sum is what learners ask about first.
14. With a model: an entry in `EXAM` of `core/exam.js`, a test on data that no setting and no luck changes, with an accuracy and an error, and which of them decides.
    If it learns step by step, an entry in `HAS` of `core/length.js` gives it a training length and a batch size. If only this lesson knows what can go wrong with a
    setting, a line in `KNOWS` of `core/advice.js`. Then run `node scripts/measure-advice.js KEY 40`: an advice that does not help clearly more often than it harms goes out again.

## The order inside a lesson

Lesson, training, quiz, labs, deep dive (`core/flow.js`). The quiz and the next lesson wait for the training. It counts when `learned(POINTS.training, KEY)` is called,
which `TrainLesson.js` does when `steps` is reached, so `steps` has to be reached within a few minutes at the usual speed. A new tab that is no step needs its words in `MORE` of `Shell.js`, or it is
missing on the overview.

## Names

Plain words first, and right beside them the standard name, once, in the idea that teaches it: "learns by heart, which is called overfitting". One thing has one
name in all lessons, labs and verdicts. `test/terms.test.js` lists the names of each lesson: add those of a new one there. A sentence that changes has to change
in `scenes/` too, and its cue words have to stay in it.

## Limits that the tests check

An idea has 60 to 329 characters, for the young 40 to 234. No brackets or signs in what is spoken. A bin of a lab has at most
24 characters, a card 80, a reason 15 to 120. The right answer may be the longest in at most three of ten questions. A film may
not reach beyond the stage, and every film has to be shown somewhere.

## Films

`python3 -m venv v && v/bin/pip install bpy pillow`, then from `app/`: `v/bin/python scripts/make_films.py -- OUT NAME --peek`, look,
and again without `--peek`. `v/bin/python scripts/trim_films.py OUT` writes `assets/films/`, `films.js` and `films.json`. A flat film has to be
named in `FRONT`.

## Before a pull request

`scripts/SceneSheet.js` to look at all new scenes on one page, light and dark. `npm run check`. Raise `version` and `versionCode` in
`app.json`. Someone who has learned for weeks gets the new lesson behind them: nothing may be locked or lost by it.
