const test = require('node:test');
const assert = require('node:assert/strict');
const { isTesting, testingOn } = require('../core/edition');
const { askedOf } = require('../core/stars');

const as = (edition, check) => { const before = process.env.EXPO_PUBLIC_EDITION; if (edition === undefined) delete process.env.EXPO_PUBLIC_EDITION; else process.env.EXPO_PUBLIC_EDITION = edition; try { check(); } finally { if (before === undefined) delete process.env.EXPO_PUBLIC_EDITION; else process.env.EXPO_PUBLIC_EDITION = before; } };

test('the app is the testing version unless it is built as the one for learners', () => {
  for (const edition of [undefined, '', 'testing']) as(edition, () => assert.equal(isTesting(), true, String(edition)));
  as('learner', () => assert.equal(isTesting(), false));
});

test('a testing mode that was left on has no effect in the version for learners', () => {
  as('learner', () => { assert.equal(testingOn({ testing: true }), false); assert.equal(askedOf({ stars: 2, testing: true }), 2); });
  as(undefined, () => { assert.equal(testingOn({ testing: true }), true); assert.equal(testingOn({ testing: false }), false); assert.equal(testingOn(undefined), false); assert.equal(askedOf({ stars: 2, testing: true }), 0); });
});
