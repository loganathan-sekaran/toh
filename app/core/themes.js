// The colours of the app. A theme has a light and a dark side, each made from seven colours that
// a person can choose. Everything else, such as softer text or the text on a button, is worked
// out from them, and a colour that could not be read on its background is made darker or
// lighter until it can. So no theme, however wild, hides its text.
const SEEDS = [
  { key: 'accent', name: 'Buttons and links' }, { key: 'page', name: 'Background' }, { key: 'panel', name: 'Cards' }, { key: 'ink', name: 'Text' },
  { key: 'hero', name: 'Start screen' }, { key: 'pop', name: 'Highlights' }, { key: 'board', name: 'Behind pictures' },
];
const theme = (key, name, light, dark) => ({ key, name, light: Object.fromEntries(SEEDS.map((s, i) => [s.key, light[i]])), dark: Object.fromEntries(SEEDS.map((s, i) => [s.key, dark[i]])) });
// Each theme has a background in its own colour, light or dark, and cards that stand out from it.
// High contrast alone stays black and white, because that is what it is for.
const BASE = [ //         accent     page       panel      ink        hero       pop        board
  theme('pico', 'Pico', ['#0e5a5e', '#d9f0ec', '#ffffff', '#12282c', '#3a2596', '#ffc93c', '#0e5a5e'], ['#7fd6cf', '#0c2629', '#17373b', '#eaf3f3', '#3a2596', '#ffc93c', '#0c4a4e']),
  theme('ocean', 'Ocean', ['#0b5cad', '#d8e9fb', '#ffffff', '#0f2438', '#0a3d78', '#ffd166', '#0b4f8a'], ['#7cc0ff', '#0a1f36', '#14304e', '#e6f1fb', '#0a3d78', '#ffd166', '#0d4272']),
  theme('forest', 'Forest', ['#2c6e33', '#dff0d2', '#ffffff', '#1c2a1a', '#234f2a', '#f6c945', '#2f5d34'], ['#9bd68a', '#13261a', '#1f3a27', '#ebf4e6', '#234f2a', '#f6c945', '#274d2c']),
  theme('sunset', 'Sunset', ['#b5391f', '#ffe4cf', '#ffffff', '#3a1a12', '#8c2340', '#ffb347', '#a63f27'], ['#ffab8a', '#2a1410', '#40201a', '#fbece6', '#7a1f3a', '#ffb347', '#74301f']),
  theme('berry', 'Berry', ['#9b1f6a', '#fbdcec', '#ffffff', '#33122a', '#5d1763', '#ffc2d9', '#7a1d5c'], ['#f59fce', '#26101f', '#3b1c31', '#fae9f3', '#5d1763', '#ffc2d9', '#5c1a48']),
  theme('candy', 'Candy', ['#c22a68', '#ffdcea', '#ffffff', '#3b2338', '#b0306f', '#8fe3c4', '#1f7d68'], ['#ff9cc2', '#2a1830', '#3c2644', '#fcedf5', '#8d2a68', '#8fe3c4', '#1c5f52']),
  theme('space', 'Space', ['#4b3fc4', '#e0defb', '#ffffff', '#1b1840', '#1d1a55', '#ffd95c', '#2f2a83'], ['#b1a8ff', '#100e2b', '#1e1b45', '#ebeafa', '#1d1a55', '#ffd95c', '#2a2670']),
  theme('desert', 'Desert', ['#8a4b12', '#f3e2c4', '#fffaf0', '#33230f', '#6b3a12', '#f2b84b', '#8a5a2b'], ['#e9b678', '#231a0d', '#37291a', '#f6ecdc', '#6b3a12', '#f2b84b', '#5f3f1f']),
  theme('slate', 'Slate', ['#33475b', '#dfe6ee', '#ffffff', '#1d252e', '#2a3947', '#c5d3e0', '#4a5f73'], ['#b4c6d8', '#161c22', '#252e37', '#e9edf1', '#2a3947', '#c5d3e0', '#34434f']),
  theme('contrast', 'High contrast', ['#0000c8', '#ffffff', '#f0f0f0', '#000000', '#000000', '#ffea00', '#000080'], ['#ffea00', '#000000', '#1c1c1c', '#ffffff', '#000000', '#ffea00', '#202060']),
];

// ---- Colours as numbers.
const isHex = (s) => /^#[0-9a-f]{6}$/i.test(s);
const parts = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const hex = (rgb) => `#${rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')}`;
const mix = (a, b, share) => { const x = parts(a), y = parts(b); return hex(x.map((v, i) => v + (y[i] - v) * share)); };
const light = (c) => { const [r, g, b] = parts(c).map((v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
// How well two colours can be told apart, from 1 to 21. Text needs 4.5 (WCAG 2, level AA).
const contrast = (a, b) => { const x = light(a), y = light(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
const least = (colour, on) => Math.min(...on.map((b) => contrast(colour, b)));
const WHITE = '#ffffff', BLACK = '#000000';
// The colour itself if it can be read on all of `on`, or else the nearest shade of it that can.
function readable(colour, on, need = 4.5) {
  if (least(colour, on) >= need) return colour;
  const towards = least(BLACK, on) >= least(WHITE, on) ? BLACK : WHITE;
  for (let k = 1; k <= 40; k++) { const c = mix(colour, towards, k / 40); if (least(c, on) >= need) return c; }
  return towards;
}
const textOn = (background) => (contrast(BLACK, background) < contrast(WHITE, background) ? WHITE : contrast('#10181a', background) >= 4.5 ? '#10181a' : BLACK);

function toHsl(colour) {
  const [r, g, b] = parts(colour).map((v) => v / 255), high = Math.max(r, g, b), low = Math.min(r, g, b), d = high - low, l = (high + low) / 2;
  if (d === 0) return { h: 0, s: 0, l };
  const h = high === r ? ((g - b) / d) % 6 : high === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return { h: (h * 60 + 360) % 360, s: d / (1 - Math.abs(2 * l - 1)), l };
}
function fromHsl({ h, s, l }) {
  const a = s * Math.min(l, 1 - l), f = (n) => { const k = (n + h / 30) % 12; return 255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1))); };
  return hex([f(0), f(8), f(4)]);
}

// ---- From the seven colours to all the app uses.
const FIXED = { // Pico looks as he always did
  light: { soft: '#4b6064', line: '#c3d6d5', onAccent: WHITE, best: '#1f8a5b', long: '#c98a00', slips: '#d0662a', circles: '#c03a3a', heroCard: '#5b3fd6', bar: '#7a5cff', heroInk: '#1d1160', onPop: '#1d1160' },
  dark: { soft: '#a5babd', line: '#2c4a4e', onAccent: '#06201f', best: '#4fc48d', long: '#e8b339', slips: '#ee8a50', circles: '#ee6f6f', heroCard: '#5b3fd6', bar: '#7a5cff', heroInk: '#1d1160', onPop: '#1d1160' },
};
const SIGNS = { light: { best: '#1f8a5b', long: '#c98a00', slips: '#d0662a', circles: '#c03a3a' }, dark: { best: '#4fc48d', long: '#e8b339', slips: '#ee8a50', circles: '#ee6f6f' } };
function palette(seeds, fixed) {
  const { page } = seeds, dark = light(page) < 0.179, end = dark ? WHITE : BLACK;
  // cards must be readable with the same text as the page
  let { panel } = seeds;
  for (let k = 1; k <= 20 && contrast(end, panel) < 6; k++) panel = mix(seeds.panel, page, k / 20);
  const on = [page, panel], ink = readable(seeds.ink, on, 7), accent = readable(seeds.accent, on), hero = readable(seeds.hero, [WHITE], 5.5), signs = SIGNS[dark ? 'dark' : 'light'];
  // lines, and the shade behind the sentence being read, which must not swallow the text
  let line = mix(ink, page, 0.82);
  for (let share = 0.84; share <= 1 && contrast(ink, line) < 4.6; share += 0.02) line = mix(ink, page, share);
  return {
    page, panel, ink, soft: readable(mix(ink, page, 0.32), on), line,
    board: seeds.board, onBoard: textOn(seeds.board), wood: dark ? '#d3ae7e' : '#e9c79a', accent, onAccent: textOn(accent),
    ...Object.fromEntries(Object.entries(signs).map(([k, v]) => [k, readable(v, on, 3)])),
    // the start screen and the welcome, a card in the same colour, points, and what should catch the eye
    hero, heroCard: readable(mix(hero, WHITE, 0.14), [WHITE]), bar: readable(mix(hero, dark ? WHITE : seeds.accent, 0.35), on, 2.5), heroInk: readable(hero, [WHITE], 9), pop: seeds.pop, onPop: textOn(seeds.pop),
    ...fixed,
  };
}
const made = new Map();
// Both sides of a theme, ready to use.
function sides(t) {
  const key = JSON.stringify([t.light, t.dark, t.key === 'pico']);
  if (!made.has(key)) { if (made.size > 60) made.clear(); made.set(key, { light: palette(t.light, t.key === 'pico' ? FIXED.light : null), dark: palette(t.dark, t.key === 'pico' ? FIXED.dark : null) }); }
  return made.get(key);
}

// ---- The learner's own themes: { key, name, from, light, dark }. The base themes never change.
const find = (key, own) => BASE.find((t) => t.key === key) || own.find((t) => t.key === key) || BASE[0];
const isBase = (key) => BASE.some((t) => t.key === key);
const freeName = (name, own) => { const taken = new Set([...BASE, ...own].map((t) => t.name.toLowerCase())); let n = name; for (let k = 2; taken.has(n.toLowerCase()); k++) n = `${name} ${k}`; return n; };
const copyOf = (t, own, now) => ({ key: `own-${now}`, name: freeName(`My ${t.name.replace(/^My /, '')}`, own), from: t.name, light: { ...t.light }, dark: { ...t.dark } });
// Changes one of the own themes. A base theme is left alone.
const changed = (own, key, change) => own.map((t) => (t.key === key ? { ...t, ...change, light: { ...t.light, ...change.light }, dark: { ...t.dark, ...change.dark } } : t));

module.exports = { BASE, SEEDS, changed, contrast, copyOf, find, freeName, fromHsl, isBase, isHex, least, mix, palette, readable, sides, textOn, toHsl };
