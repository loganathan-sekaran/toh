// The skills in .claude/skills: each can be found, says what it is for, and its scripts do what it says.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync, spawnSync } = require('child_process');

const HOME = path.join(__dirname, '..', '..', '.claude', 'skills');
const SKILLS = fs.readdirSync(HOME).filter((name) => fs.statSync(path.join(HOME, name)).isDirectory());
const read = (...at) => fs.readFileSync(path.join(HOME, ...at), 'utf8');
const files = (folder) => fs.readdirSync(folder, { withFileTypes: true }).flatMap((f) => (f.isDirectory() ? files(path.join(folder, f.name)) : [path.join(folder, f.name)]));
const scratch = () => fs.mkdtempSync(path.join(os.tmpdir(), 'skills-'));

test('every skill has a name, a description that says when to use it, and only files that exist', () => {
  assert.ok(SKILLS.length >= 9);
  for (const name of SKILLS) {
    const [, head, body] = read(name, 'SKILL.md').match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
    assert.equal(head.match(/^name: (.*)$/m)[1], name);
    const about = head.match(/^description: (.*)$/m)[1];
    assert.ok(about.length <= 1024 && !/[<>]/.test(about) && /\bUse (when|for|to)\b/.test(about), name);
    for (const [, file] of body.matchAll(/`((?:scripts|assets)\/[\w.-]+)`?/g)) assert.ok(name === 'add-lesson' || fs.existsSync(path.join(HOME, name, file)), `${name}: ${file}`);
    assert.ok(read('README.md').includes(`(${name}/SKILL.md)`), name);
  }
});

test('the scripts can be read by the machine they are for', () => {
  for (const file of SKILLS.flatMap((name) => files(path.join(HOME, name)))) {
    if (file.endsWith('.js')) execFileSync(process.execPath, ['--check', file]);
    if (file.endsWith('.json')) JSON.parse(fs.readFileSync(file, 'utf8'));
    if (file.endsWith('.sh')) execFileSync('bash', ['-n', file]);
    if (file.endsWith('.py')) execFileSync('python3', ['-c', 'import ast, sys; ast.parse(open(sys.argv[1]).read())', file]);
  }
});

test('teaching-lessons: a good lesson passes, and what is wrong with another is named', () => {
  const { check } = require(path.join(HOME, 'teaching-lessons/scripts/check-lesson.js')), good = JSON.parse(read('teaching-lessons', 'assets', 'lesson.json'));
  assert.deepEqual(check(good).faults, []);
  const bad = JSON.parse(JSON.stringify(good));
  bad.ideas[0].say = 'Too short (and with brackets)';
  bad.quiz[1].idea = 'Something else';
  bad.quiz[0].options[1].text = bad.quiz[0].options[0].text;
  delete bad.quiz[0].options[2].why;
  const found = check(bad).faults.join('\n');
  for (const what of [/29 characters/, /does not end as a sentence/, /stumbles over/, /no question about "Asking too much"/, /is no idea of this lesson/, /two choices are alike/, /does not say why/]) assert.match(found, what);
  assert.ok(check({ ...good, ages: [6, 8] }).faults.length > 0, 'the same words are too hard for a child of 6');
});

test('coverage-gate: untested new lines are found, and too many of them fail', () => {
  const { report } = require(path.join(HOME, 'coverage-gate/scripts/check-coverage.js')), root = scratch(), git = (...args) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.com', '-c', 'commit.gpgsign=false', ...args], { cwd: root, stdio: 'pipe' });
  const write = (name, text) => { fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true }); fs.writeFileSync(path.join(root, name), text); };
  write('a.js', 'one\ntwo\n'); git('init', '-q', '-b', 'main'); git('add', '-A'); git('commit', '-qm', 'first');
  write('a.js', 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n'); write('test/a.js', 'not counted\n');
  const lcov = (hits) => write('coverage/x.info', `SF:a.js\n${hits.map((h, i) => `DA:${i + 1},${h}`).join('\n')}\nend_of_record\n`), said = [], settings = { lcov: ['coverage/x.info'], code: '\\.js$', leaveOut: '^(test|coverage)/', percent: 85, smallChange: 3 };
  lcov([1, 1, 1, 1, 1, 1, 1]); assert.deepEqual(report(settings, root, 'main', (t) => said.push(t)), []);
  lcov([1, 1, 0, 0, 0, 0, 1]);
  assert.deepEqual(report(settings, root, 'main', (t) => said.push(t)), ['the whole project is at 42.8%', 'the new code is at 20%']);
  assert.match(said.join('\n'), /a\.js: 3-6/);
  assert.match((report(settings, root, 'nowhere', (t) => said.push(t)), said.join('\n')), /"nowhere" is not known/);
  fs.rmSync(root, { recursive: true });
});

test('tiny-models-js: the models learn there as they do in the app, and measure.js says how well', () => {
  const at = (file) => path.join(HOME, 'tiny-models-js/assets', file), { measure } = require(at('measure.js')), { Tree } = require(at('tree.js')), { Diffusion } = require(at('diffusion.js')), { Gan } = require(at('gan.js')), { Boundary } = require(at('boundary.js'));
  const tree = measure((seed) => new Tree({ pattern: 'ring', questions: 7, trees: 1, mistakes: 'none' }, seed), 40, 5);
  assert.ok(tree.unseen.middle > 0.95 && tree.unseen.lowest <= tree.unseen.middle && tree.unseen.middle <= tree.unseen.highest);
  for (const [make, steps, better] of [[() => new Diffusion({ shape: 'four', turns: 5, rate: 0.01 }, 1), 150, (a, b) => b.apart < a.apart], [() => new Gan({ shape: 'four', rate: 0.003, balance: 3 }, 1), 200, (a, b) => b.apart < a.apart], [() => new Boundary({ pattern: 'corners', units: 8, layers: 1, rate: 0.03 }, 1), 200, (a, b) => b.unseen > a.unseen]]) {
    const sim = make(), before = sim.scores(); for (let k = 0; k < steps; k++) sim.step();
    assert.ok(better(before, sim.scores()), sim.constructor.name);
  }
  const run = spawnSync(process.execPath, [at('measure.js'), at('tree.js'), 'Tree', 'steps=9', 'runs=3', 'pattern=ring', 'mistakes=none', 'trees=1', '--', 'questions=1', 'questions=7'], { encoding: 'utf8' });
  assert.match(run.stdout, /questions=1: .*unseen 0\.\d{3} \(0\.\d{3} to 0\.\d{3}\)[\s\S]*questions=7: /);
});

test('narrated-scenes: the kit and the stage work without the app, and the example in its text is sound', () => {
  const kit = require(path.join(HOME, 'narrated-scenes/assets/kit.js')), { actorsAt, faults } = require(path.join(HOME, 'narrated-scenes/assets/stage.js'));
  const [, sentence, scene] = read('narrated-scenes', 'SKILL.md').match(/'(A threshold[^']*)': (\[[\s\S]*?\]),\n\n/), made = new Function(...Object.keys(kit), `return ${scene}`)(...Object.values(kit));
  assert.deepEqual(faults(made, sentence, {}), []);
  assert.equal(actorsAt(made, sentence, 0).filter((a) => a.here).length, 3);
  assert.equal(actorsAt(made, sentence, sentence.length).filter((a) => a.here).length, 5);
});

test('teaching-lessons: an explanation in pages is checked, and the words to explain are found where they come up first', () => {
  const { check } = require(path.join(HOME, 'teaching-lessons/scripts/check-explanation.js')), good = JSON.parse(read('teaching-lessons', 'assets', 'explanation.json'));
  assert.deepEqual(check(good), { faults: [], first: { 'The model': ['neuron'], 'What it learns': ['weight'], Error: ['loss'] } });
  const bad = { ...good, pages: [{ ...good.pages[1], say: 'Watch the dots move.' }, ...good.pages.slice(0, 7), good.pages[1]] }, found = check(bad).faults.join('\n');
  for (const what of [/no page says "back"/, /do not follow the order/, /does not say what the thing is/, /20 characters/, /two pages are called "What is it for\?"/]) assert.match(found, what);
  const run = spawnSync(process.execPath, [path.join(HOME, 'teaching-lessons/scripts/check-explanation.js'), path.join(HOME, 'teaching-lessons/assets/explanation.json')], { encoding: 'utf8' });
  assert.match(run.stdout, /explain on "Error": loss[\s\S]*no faults/); assert.equal(run.status, 0);
  const { crowded } = require(path.join(HOME, 'teaching-lessons/assets/diagram.js'));
  assert.equal(crowded({ parts: { a: { x: 50, y: 25, text: 'one' }, b: { x: 52, y: 25, text: 'two' } } }).length, 1);
});

test('quiz-review: a choice that can be defended and a page that does not explain are pointed out', () => {
  const { everyDraw, review, sheet } = require(path.join(HOME, 'quiz-review/scripts/review-quiz.js')), bank = JSON.parse(read('quiz-review', 'assets', 'quiz.json')), { gaps, doubts } = review(bank), [before, after] = bank.quiz;
  assert.deepEqual(gaps.map((g) => g.ask), [before.ask]);
  assert.deepEqual(doubts.map((d) => [d.ask, d.text]), [[before.ask, 'A good model'], [before.ask, 'A broken model']]);
  const admits = (why) => review({ ideas: bank.ideas, quiz: [{ ...after, options: [after.options[0], { text: 'Something', why }] }] }).doubts.length;
  for (const why of ['True, but not the reason.', 'Legs help a little. The weight helps most.', 'That can happen, but it is rare.', 'Length plays a part.', 'It is not the only reason.']) assert.equal(admits(why), 1, why);
  for (const why of ['A cat is no dog.', 'Then the sum would be 5.']) assert.equal(admits(why), 0, why);
  assert.equal(review({ quiz: [after] }).gaps[0].share, 0); // no such page
  assert.match(sheet(bank), /The guess to beat \| Somebody[^\n]*\n \+ Your model is no better[^\n]*\n - It has learned/);
  // a model that is sometimes 1 better than the guess makes "it is better" right for some learners
  const make = (random) => ({ ask: 'x', guess: 60, model: 59 + Math.floor(random() * 4) });
  assert.ok(everyDraw(make, (x) => x.model >= x.guess || 'the model is better here').length > 10); assert.equal(everyDraw(make, () => true).length, 0);
  const out = path.join(scratch(), 'all.txt'), run = spawnSync(process.execPath, [path.join(HOME, 'quiz-review/scripts/review-quiz.js'), path.join(HOME, 'quiz-review/assets/quiz.json'), `--sheet=${out}`], { encoding: 'utf8' });
  assert.match(run.stdout, /DOUBT[\s\S]*GAP[\s\S]*2 questions/); assert.match(fs.readFileSync(out, 'utf8'), /A broken model  \[It works/);
});

test('tiny-models-js: a model that is watched learns the same, and what is cramped is found', () => {
  const at = (file) => path.join(HOME, 'tiny-models-js/assets', file), { walk } = require(at('walk.js')), { tight } = require(at('columns.js')), { Boundary } = require(at('boundary.js'));
  const make = () => new Boundary({ pattern: 'corners', units: 4, layers: 1, rate: 0.03 }, 3), watched = make(), plain = make(), see = (sim) => ({ say: ['in', 'out', 'changed'], layers: [], now: sim.predict([0, 0]) });
  for (let k = 0; k < 5; k++) { let parts = 1; while (!walk(watched, see)) parts++; assert.equal(parts, 3); plain.step(); }
  assert.deepEqual(watched.scores(), plain.scores());
  assert.ok(tight({ layers: [{ name: 'a', nodes: [{ text: 'a text that is long' }] }, { name: 'b', nodes: [{ text: 'and one more of them' }] }] }, 200, 130).length > 0);
});
