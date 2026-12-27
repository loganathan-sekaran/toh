const test = require('node:test');
const assert = require('node:assert');
const app = require('../app.json').expo;

test('the app is installed under its own name, the same on both kinds of phone', () => {
  assert.equal(app.name, 'Easy Learn AI');
  assert.equal(app.android.package, 'org.vishag.easylearnai');
  assert.equal(app.ios.bundleIdentifier, app.android.package);
  assert.match(app.version, /^\d+\.\d+\.\d+$/);
  assert.ok(Number.isInteger(app.android.versionCode) && app.android.versionCode > 50);
});
