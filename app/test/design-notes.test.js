const test = require('node:test');
const assert = require('node:assert');
const { DESIGN_NOTES } = require('../design-notes');

// The values each control in the app offers. A "try it" button must stay within them.
const ALLOWED = {
  hanoi: { notes: [4, 6, 8, 12, 16, 24], rate: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], curiosity: [0, 0.05, 0.1, 0.3, 0.6, 1],
    practiceMoves: [15, 30, 60, 120, 240, 480], model: ['reader', 'dense', 'table'] },
  digits: { rate: [0.003, 0.01, 0.03, 0.1, 0.3, 1], examples: [20, 50, 100, 300, 1200], moved: [true, false], model: ['conv', 'dense', 'nearest'] },
};
ALLOWED.river = ALLOWED.hanoi;

test('every example has design notes, and every step is complete', () => {
  assert.deepEqual(Object.keys(DESIGN_NOTES).sort(), ['digits', 'hanoi', 'river']);
  for (const [subject, steps] of Object.entries(DESIGN_NOTES)) {
    assert.ok(steps.length >= 3, subject);
    for (const step of steps) {
      assert.ok(step.question.endsWith('?'), step.question);
      assert.ok(step.text.length > 0 && step.text.every((p) => p.length > 40), step.question);
      assert.ok(step.decision.length > 20, step.question);
      for (const [setting, outcome, share, chosen] of step.rows || []) {
        assert.ok(setting && outcome, step.question);
        assert.ok(share === null || (share >= 0 && share <= 1), `${step.question}: ${setting}`);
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
