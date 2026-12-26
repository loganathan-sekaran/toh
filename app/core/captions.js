// How the captions over the scenes look, from what is chosen in Settings. Colours are hex. The text
// on a highlight is dark or light by itself, so that it can always be read.
const { contrast, isHex, textOn } = require('./themes');

// `clear` is how much of the scene shows through the box, in percent. `sentence` and `word` are the
// highlights: a colour, 'none', or 'theme' for the highlight of the theme.
const USUAL = { ink: '#ffffff', back: '#09161a', clear: 50, sentence: 'none', word: 'theme' };
const COLOURS = [['#ffffff', 'White'], ['#09161a', 'Black'], ['#ffc93c', 'Yellow'], ['#ff9f45', 'Orange'], ['#ff8fb1', 'Pink'], ['#c9a2ff', 'Lilac'], ['#8fc7ff', 'Light blue'], ['#7fe3d4', 'Mint'], ['#a6e36e', 'Light green'], ['#e2513b', 'Red'], ['#5b3fd6', 'Purple'], ['#1f5fbf', 'Blue'], ['#0f7a56', 'Green']];

const through = (hex, clear) => `rgba(${[1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(', ')}, ${Math.round(100 - clear) / 100})`;

function captionLook(chosen, themeColour) {
  const saved = { ...USUAL, ...chosen }, colour = (key) => (isHex(saved[key]) ? saved[key] : USUAL[key]);
  const mark = (value) => { const back = value === 'theme' ? themeColour : value; return isHex(back) ? { backgroundColor: back, color: textOn(back) } : null; };
  const ink = colour('ink'), clear = Math.max(0, Math.min(100, Number.isFinite(saved.clear) ? saved.clear : USUAL.clear));
  return {
    ink, clear, box: through(colour('back'), clear),
    // an edge around the letters, against whatever shows through
    edge: contrast(ink, '#000000') > contrast(ink, '#ffffff') ? 'rgba(0, 0, 0, 0.85)' : 'rgba(255, 255, 255, 0.85)',
    sentence: mark(saved.sentence), word: mark(saved.word),
  };
}

module.exports = { COLOURS, USUAL, captionLook };
