// Turns the Expo web export in dist/ into a self-contained page in dist/page/.
//   npm run page
const fs = require('fs');
const path = require('path');

const dist = path.join(__dirname, '..', 'dist');
const page = path.join(dist, 'page');
const js = path.join(dist, '_expo/static/js/web');
fs.rmSync(page, { recursive: true, force: true });
fs.mkdirSync(page, { recursive: true });
// The bundle asks for its pictures at /assets/..., which only works at the top of a site.
// Copy them beside the page and point the bundle at the copies.
const bundle = fs.readFileSync(path.join(js, fs.readdirSync(js).find((f) => f.endsWith('.js'))), 'utf8');
fs.writeFileSync(path.join(page, 'app.js'), bundle.split('"/assets/').join('"assets/'));
if (fs.existsSync(path.join(dist, 'assets'))) fs.cpSync(path.join(dist, 'assets'), path.join(page, 'assets'), { recursive: true });
fs.writeFileSync(path.join(page, 'index.html'), `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Easy Learn AI</title>
<meta name="claude:search" content="A learning app where small AI models learn live while you watch. A home screen shows a path of levels, from the basics and a single neuron through pictures, language and games to how chatbots work, and a Lab for making your own. Each lesson has narrated, animated ideas with a robot tutor called Professor Pico, a live training view with play and step controls, scores, a quiz, and settings to change. An AI playground and course for beginners.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0b1a1c);--ink:light-dark(#12282c,#eaf3f3)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
html,body,#root{height:100%}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;overflow:hidden}
#root{display:flex}[tabindex]:focus-visible,[role]:focus-visible{outline:3px solid #ef8a2b;outline-offset:2px}
</style>
</head>
<body>
<div id="root"><p style="margin:24px 16px">Loading the learner...</p></div>
<script src="app.js" defer></script>
</body>
</html>
`);
console.log('page written to', page);
