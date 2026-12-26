// The 8x8 pictures of handwritten digits that ship with the app, unpacked once.
const data = require('./digits-data.json');
const { loadDigits } = require('./digits');

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function fromBase64(text) {
  const out = [];
  let bits = 0, held = 0;
  for (const ch of text) {
    const v = LETTERS.indexOf(ch);
    if (v < 0) continue;
    held = ((held << 6) | v) & 0xffff; bits += 6;
    if (bits >= 8) { bits -= 8; out.push((held >> bits) & 255); }
  }
  return out;
}

module.exports = { ALL: loadDigits(data, fromBase64) };
