// Fails when too few lines are run by a test: of the whole project, or of the lines a change adds or alters.
//   node check-coverage.js coverage-gate.json [base]      base: what the change is compared with, origin/main if left out
const fs = require('fs'), path = require('path');
const { execFileSync } = require('child_process');

const share = (hit, of) => (of ? Math.floor((1000 * hit) / of) / 10 : 100);
const ranges = (list) => { const out = []; for (const n of list) { const last = out[out.length - 1]; if (last && n === last[1] + 1) last[1] = n; else out.push([n, n]); } return out.map(([a, b]) => (a === b ? a : `${a}-${b}`)).join(', '); };

// { file: { line: hits } } out of one or more lcov files. A line counts as tested if any run reached it.
function read(files, root, isCode) {
  const all = {};
  for (const name of files) {
    const at = path.join(root, name);
    if (!fs.existsSync(at)) throw new Error(`${name} is missing. Run the tests with coverage first.`);
    let lines = null;
    for (const row of fs.readFileSync(at, 'utf8').split('\n')) {
      if (row.startsWith('SF:')) { const file = path.relative(root, path.resolve(root, row.slice(3).trim())).split(path.sep).join('/'); lines = isCode(file) ? all[file] = all[file] || {} : null; }
      else if (lines && row.startsWith('DA:')) { const [line, hits] = row.slice(3).split(',').map(Number); lines[line] = Math.max(lines[line] || 0, hits); }
    }
  }
  return all;
}
// The lines of each file that differ from `base`, new files that git does not know yet included.
function changed(base, root, isCode) {
  const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8', maxBuffer: 1 << 28 });
  let from;
  try { from = git('merge-base', base, 'HEAD').trim(); } catch (error) { return null; }
  const out = {};
  let file = null;
  for (const row of git('diff', '-U0', '--relative', from, '--', '.').split('\n')) {
    if (row.startsWith('+++ ')) { file = row.startsWith('+++ b/') ? row.slice(6) : null; continue; }
    const hunk = file && isCode(file) && row.match(/^@@ -\S+ \+(\d+)(?:,(\d+))? @@/);
    if (hunk) for (let k = 0; k < (hunk[2] === undefined ? 1 : Number(hunk[2])); k++) (out[file] = out[file] || []).push(Number(hunk[1]) + k);
  }
  for (const fresh of git('ls-files', '--others', '--exclude-standard').split('\n')) if (fresh && isCode(fresh)) out[fresh] = fs.readFileSync(path.join(root, fresh), 'utf8').split('\n').map((_, i) => i + 1);
  return out;
}

function report({ lcov, code, leaveOut, percent = 85, smallChange = 3 }, root, base = 'origin/main', say = console.log) {
  const isCode = (file) => new RegExp(code).test(file) && !(leaveOut && new RegExp(leaveOut).test(file)), lines = read(lcov, root, isCode), problems = [];
  const every = Object.values(lines).flatMap((file) => Object.values(file)), hit = every.filter((hits) => hits > 0).length;
  say(`Whole project: ${share(hit, every.length)}% of ${every.length} lines are tested (at least ${percent}% is needed).`);
  if (share(hit, every.length) < percent) problems.push(`the whole project is at ${share(hit, every.length)}%`);
  const fresh = changed(base, root, isCode);
  if (!fresh) { say(`New code: not checked, because "${base}" is not known here.`); return problems; }
  let good = 0, of = 0;
  const missed = [];
  for (const [file, numbers] of Object.entries(fresh)) {
    const known = lines[file], source = known || !fs.existsSync(path.join(root, file)) ? [] : fs.readFileSync(path.join(root, file), 'utf8').split('\n');
    // of a file that no test loads, every line with code in it is untested
    const counted = numbers.filter((n) => (known ? known[n] !== undefined : (source[n - 1] || '').trim() && !/^\s*(\/\/|#|\*|\/\*)/.test(source[n - 1]))), open = counted.filter((n) => !known || known[n] === 0);
    of += counted.length; good += counted.length - open.length;
    if (open.length) missed.push(`  ${file}: ${ranges(open)}`);
  }
  say(`New code against ${base}: ${share(good, of)}% of ${of} changed lines are tested (at least ${percent}% is needed).`);
  if (missed.length) say(`Changed lines that no test reaches:\n${missed.join('\n')}`);
  if (share(good, of) < percent && of - good > smallChange) problems.push(`the new code is at ${share(good, of)}%`);
  return problems;
}

module.exports = { changed, read, report, share };
if (require.main === module) {
  const settings = process.argv[2] || 'coverage-gate.json', problems = report(JSON.parse(fs.readFileSync(settings, 'utf8')), path.dirname(path.resolve(settings)), process.argv[3]);
  if (problems.length) { console.error(`\nNot enough tests: ${problems.join(', and ')}.`); process.exit(1); }
  console.log('Enough of it is tested.');
}
