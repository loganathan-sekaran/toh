// The rule for tests: at least 85% of the lines of the whole app, and at least 85% of the lines a
// change adds or alters, are run by a test. `npm run check` runs every test and then this.
//
//   node scripts/check-coverage.js [base]     base: what the change is compared with, origin/master if left out
//
// It reads what the two test runs wrote into coverage/: logic.info (node's runner, for core/ and the
// texts) and lcov.info (Jest, for the screens). A line counts as tested if either run reached it.
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const NEED = 85, SMALL = 3; // percent, and how many untested new lines a small change may have
const app = path.join(__dirname, '..'), repo = path.join(app, '..');
// What counts as code of the app: not the tests, not the scripts that make pictures, not lists that a script wrote.
const isCode = (file) => /\.js$/.test(file) && !/^(test|ui-test|scripts|node_modules|dist|coverage|preview|models3d|android|ios)\//.test(file) && !['jest.config.js', 'index.js', 'models.js', 'films.js', 'babel.config.js', 'metro.config.js'].includes(file);

// { file: { line: hits } } from a file in lcov form.
function read(name) {
  const lines = {}, at = path.join(app, 'coverage', name);
  if (!fs.existsSync(at)) throw new Error(`${name} is missing: run "npm run check", which makes it`);
  let file = null;
  for (const row of fs.readFileSync(at, 'utf8').split('\n')) {
    if (row.startsWith('SF:')) { file = path.relative(app, path.resolve(app, row.slice(3))).split(path.sep).join('/'); if (!lines[file]) lines[file] = {}; }
    else if (row.startsWith('DA:') && file) { const [line, hits] = row.slice(3).split(',').map(Number); lines[file][line] = Math.max(lines[file][line] || 0, hits); }
  }
  return lines;
}
// Tested by either run.
function merged() {
  const all = {};
  for (const part of [read('logic.info'), read('lcov.info')]) for (const [file, lines] of Object.entries(part)) { if (!isCode(file)) continue; all[file] = all[file] || {}; for (const [line, hits] of Object.entries(lines)) all[file][line] = Math.max(all[file][line] || 0, hits); }
  return all;
}
// The lines of each file of the app that differ from `base`: { file: [line, ...] }.
function changed(base) {
  let from;
  try { from = execFileSync('git', ['merge-base', base, 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim(); } catch (e) { return null; }
  const out = {}, diff = execFileSync('git', ['diff', '-U0', from, '--', 'app'], { cwd: repo, encoding: 'utf8', maxBuffer: 1 << 28 });
  let file = null;
  for (const row of diff.split('\n')) {
    if (row.startsWith('+++ ')) { file = row.startsWith('+++ b/app/') ? row.slice('+++ b/app/'.length) : null; continue; }
    const hunk = file && row.match(/^@@ -\S+ \+(\d+)(?:,(\d+))? @@/);
    if (hunk && isCode(file)) { const first = Number(hunk[1]), count = hunk[2] === undefined ? 1 : Number(hunk[2]); for (let k = 0; k < count; k++) (out[file] = out[file] || []).push(first + k); }
  }
  return out;
}
const share = (hit, of) => (of ? Math.floor(1000 * hit / of) / 10 : 100);

function report(base = 'origin/master') {
  const lines = merged(), problems = [];
  let hit = 0, of = 0;
  for (const file of Object.values(lines)) for (const hits of Object.values(file)) { of++; if (hits > 0) hit++; }
  console.log(`Whole app: ${share(hit, of)}% of ${of} lines are tested (at least ${NEED}% is needed).`);
  if (share(hit, of) < NEED) problems.push(`the whole app is at ${share(hit, of)}%`);

  const fresh = changed(base);
  if (!fresh) console.log(`New code: not checked, because "${base}" is not known here.`);
  else {
    let newHit = 0, newOf = 0;
    const missed = [];
    for (const [file, numbers] of Object.entries(fresh)) {
      const known = lines[file];
      // a new file that no test loads has every line untested
      const source = known ? null : fs.existsSync(path.join(app, file)) ? fs.readFileSync(path.join(app, file), 'utf8').split('\n') : [];
      const open = numbers.filter((n) => (known ? known[n] === 0 : (source[n - 1] || '').trim() && !/^\s*(\/\/|\*|\/\*)/.test(source[n - 1])));
      const counted = known ? numbers.filter((n) => known[n] !== undefined).length : open.length;
      newOf += counted; newHit += counted - open.length;
      if (open.length) missed.push(`  ${file}: line${open.length > 1 ? 's' : ''} ${open.slice(0, 12).join(', ')}${open.length > 12 ? ', ...' : ''}`);
    }
    console.log(`New code against ${base}: ${share(newHit, newOf)}% of ${newOf} changed lines are tested (at least ${NEED}% is needed).`);
    if (missed.length) console.log(`Changed lines that no test reaches:\n${missed.join('\n')}`);
    if (share(newHit, newOf) < NEED && newOf - newHit > SMALL) problems.push(`the new code is at ${share(newHit, newOf)}%`);
  }
  return problems;
}

if (require.main === module) {
  const problems = report(process.argv[2]);
  if (problems.length) { console.error(`\nNot enough tests: ${problems.join(', and ')}. Add tests for the lines above.`); process.exit(1); }
  console.log('Enough of it is tested.');
}
module.exports = { changed, isCode, read, share };
