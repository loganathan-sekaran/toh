// The streak is a processor that stays switched on, on its counter and on its badges. No picture of
// the app is a flame.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const app = path.join(__dirname, '..');
const read = (file) => fs.readFileSync(path.join(app, file), 'utf8');

test('the streak badges are drawn with the processor, not with a flame', () => {
  const script = read('scripts/make_pictures.py');
  for (const days of ['3', '7', '30']) assert.match(script, new RegExp(`"streak${days}": medal\\([^)]*chip_with\\("${days}"\\)`));
  assert.doesNotMatch(script, /fire_with/);
  for (const name of ['streak3', 'streak7', 'streak30']) assert.ok(fs.existsSync(path.join(app, 'assets/badges', `${name}.png`)));
});

test('no screen shows the flame any more', () => {
  assert.equal(fs.existsSync(path.join(app, 'assets/props/fire.png')), false);
  for (const file of ['Prop.js', 'Progress.js', 'Celebrate.js', 'Home.js', 'Counters.js']) assert.doesNotMatch(read(file), /['"]fire['"]|fire\.png/);
  assert.ok(fs.existsSync(path.join(app, 'assets/icons/streak.png')));
  assert.ok(fs.existsSync(path.join(app, 'assets/icons/points.png')));
});
