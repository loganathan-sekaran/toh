---
name: coverage-gate
description: Set up a rule that every change comes with tests, enforced by a script and a GitHub check - a minimum share of tested lines for the whole project and for the lines a change adds. Use when somebody wants tests to be required for every feature and fix, a coverage threshold, or a check that blocks a merge.
---

# Tests with every change

A threshold for the whole project alone is weak: in a large project a new, untested feature hardly moves it. So check two
shares: all lines, and the lines that this change adds or alters.

1. Let every test run write its coverage as lcov. Node: `node --test --experimental-test-coverage --test-reporter=lcov
   --test-reporter-destination=coverage/logic.info`. Jest: `--coverage --coverageReporters=lcovonly`. Python:
   `coverage lcov`. Several runs may each write a file: a line counts as tested if any of them reached it.
2. Copy `scripts/check-coverage.js` and write a `coverage-gate.json` beside the code (see `assets/coverage-gate.json`): the
   lcov files, the folder that counts, what does not count, and the percent.
3. Run it after the tests: `node check-coverage.js coverage-gate.json origin/main`. It names the changed lines that no test
   reaches and fails below the limit. A change with three untested lines or fewer passes.
4. Add `assets/tests.yml` as a workflow, with `fetch-depth: 0`, or the script cannot see what the change is compared with.
5. Write the rule into the project's CLAUDE.md, so that everybody keeps to it: a fix first gets a test that fails without
   it; never lower the limit, skip a test or leave a file out to get a change through; no merge while the check fails.

## What works in practice

- Put logic where it can be tested without a screen, and test screens by using the app as a person would: find things by
  the name a person sees, tap, and look at what is there.
- Test texts and data as well. Every lesson, rule and link in a data file can be checked by a loop: nothing missing, nothing
  twice, sums that are right, names that exist, lengths that fit the screen.
- Leave out only what a script wrote and what draws pictures. Everything else counts.
- Re-run only what failed while you fix it, and everything once at the end.
