const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { DESIGN_NOTES } = require('../design-notes');
const VALUES = require('../setting-values');
const { MODELS: PUZZLE_MODELS } = require('../core/models');
const { MODELS: DIGIT_MODELS } = require('../core/digits');
const { TRAINED } = require('../lessons');
const { render } = require('../scripts/write-design-notes');

// The values each control in the app offers, from the same lists the screens use.
const ALLOWED = {
  hanoi: { ...VALUES.puzzles, model: Object.keys(PUZZLE_MODELS) },
  digits: { ...VALUES.digits, moved: [true, false], model: Object.keys(DIGIT_MODELS) },
};
ALLOWED.river = ALLOWED.hanoi;
for (const lesson of TRAINED) ALLOWED[lesson.key] = Object.fromEntries(lesson.settings.map((s) => [s.key, s.values || Object.keys(s.options)]));

test('every example has design notes, and every step is complete', () => {
  assert.deepEqual(Object.keys(DESIGN_NOTES).sort(), ['digits', 'hanoi', 'river', ...TRAINED.map((l) => l.key)].sort());
  for (const [subject, steps] of Object.entries(DESIGN_NOTES)) {
    assert.ok(steps.length >= 3, subject);
    for (const step of steps) {
      assert.ok(step.question.endsWith('?'), step.question);
      assert.ok(step.text.length > 0 && step.text.every((p) => p.length > 40), step.question);
      assert.ok(step.decision.length > 20, step.question);
      for (const [setting, outcome, share, chosen] of step.rows || []) {
        assert.ok(setting && outcome, step.question);
        assert.ok(share === null || share === 'failed' || (share >= 0 && share <= 1), `${step.question}: ${setting}`);
        assert.equal(typeof chosen, 'boolean');
      }
      if (step.rows) assert.ok(step.rows.filter((r) => r[3]).length <= 1, `${step.question}: one chosen row at most`);
      assert.equal(!!step.rows, !!step.bar, `${step.question}: rows come with a note on what the bars show`);
    }
  }
});

test('every "try it" button changes a real setting to a value the app offers', () => {
  for (const [subject, steps] of Object.entries(DESIGN_NOTES)) {
    for (const step of steps) {
      for (const [label, settings] of step.tryIt || []) {
        assert.ok(label.length > 3);
        for (const [key, value] of Object.entries(settings)) {
          assert.ok(ALLOWED[subject][key], `${subject}: unknown setting ${key}`);
          assert.ok(ALLOWED[subject][key].includes(value), `${subject}: ${key} = ${value} is not on offer`);
        }
      }
    }
  }
});

test('rows and buttons are distinct within a step, and the written copy is up to date', () => {
  for (const steps of Object.values(DESIGN_NOTES)) {
    for (const step of steps) {
      for (const list of [step.rows || [], step.tryIt || []]) assert.equal(new Set(list.map((r) => r[0])).size, list.length, step.question);
    }
  }
  const written = fs.readFileSync(path.join(__dirname, '..', '..', 'docs', 'DESIGN_NOTES.md'), 'utf8');
  assert.equal(written, render(), 'run `npm run notes`');
});
