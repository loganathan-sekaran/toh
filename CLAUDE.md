# Working on this repository

The app is in `app/` (React Native with Expo). Its README says how it is built.

## Tests come with every change

- Every new feature and every fix comes with tests in the same pull request. A fix first gets a test
  that fails without it.
- Logic goes into `app/core/` and is tested in `app/test/` with node's own runner. Screens are tested
  in `app/ui-test/` with Jest: the real app is started and used as a learner would use it.
- Before a pull request is opened or merged, run `npm run check` in `app/`. It runs every test and then
  `scripts/check-coverage.js`, which fails when
  - less than 85% of the lines of the whole app are run by a test, or
  - less than 85% of the lines the change adds or alters are run by a test (a change with three
    untested lines or fewer passes).
- The same check runs on every pull request (`.github/workflows/tests.yml`). Do not merge while it fails,
  and do not lower the 85%, skip a test or leave a file out of the count to get it through.
- Nothing here is ever tried on a real phone by the tests. Say so when reporting what was checked.

## Skills

What was worked out here is kept as skills in `.claude/skills/` (see its README): `add-lesson` for this app, and general ones for
teaching texts, questions with choices, narrated scenes, Blender films, small models, walking through an app as different people, the rule about tests
and Android builds. Use them, and when something new is learned, add it there in the same pull request.
