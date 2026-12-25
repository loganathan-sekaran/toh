// Turns the Expo web export in dist/ into a self-contained page in dist/page/.
//   npm run page
const fs = require('fs');
const path = require('path');

const dist = path.join(__dirname, '..', 'dist');
const page = path.join(dist, 'page');
const js = path.join(dist, '_expo/static/js/web');
fs.rmSync(page, { recursive: true, force: true });
fs.mkdirSync(page, { recursive: true });
fs.copyFileSync(path.join(js, fs.readdirSync(js).find((f) => f.endsWith('.js'))), path.join(page, 'app.js'));
fs.writeFileSync(path.join(page, 'index.html'), `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Watch it learn</title>
<meta name="claude:search" content="Small models learn live in the browser while you watch. In Puzzles, a model learns the Tower of Hanoi or the farmer, wolf, goat and cabbage river crossing by reinforcement learning, step by step, forwards or backwards. In Digits, a convolutional network, a dense network or a nearest-example memory learns to read handwritten digits, showing its filters and feature maps, with a drawing pad. Change models and hyperparameters and compare runs. An AI learning playground.">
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
