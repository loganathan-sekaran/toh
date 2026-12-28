const test = require('node:test');
const assert = require('node:assert');
const { BASE, SEEDS, changed, contrast, copyOf, find, fromHsl, isBase, isHex, least, sides, toHsl } = require('../core/themes');

const check = (c, where) => {
  for (const [k, v] of Object.entries(c)) assert.ok(isHex(v), `${where}: ${k} is ${v}`);
  assert.ok(least(c.ink, [c.page, c.panel]) >= 4.5, `${where}: text`);
  assert.ok(contrast(c.ink, c.line) >= 4.5, `${where}: the sentence being read`);
  for (const k of ['soft', 'accent']) assert.ok(least(c[k], [c.page, c.panel]) >= 4.4, `${where}: ${k} ${least(c[k], [c.page, c.panel]).toFixed(2)}`);
  for (const k of ['best', 'slips', 'circles']) assert.ok(least(c[k], [c.page, c.panel]) >= 2.9, `${where}: ${k}`);
  for (const [a, b] of [['onAccent', 'accent'], ['onPop', 'pop'], ['onBoard', 'board']]) assert.ok(contrast(c[a], c[b]) >= 4.4, `${where}: ${a}`);
  for (const k of ['hero', 'heroCard', 'heroInk']) assert.ok(contrast(c[k], '#ffffff') >= 4.5, `${where}: ${k}`);
};

test('ten base themes, each readable in light and in dark', () => {
  assert.equal(BASE.length, 10);
  assert.equal(new Set(BASE.map((t) => t.key)).size, 10); assert.equal(new Set(BASE.map((t) => t.name)).size, 10);
  for (const t of BASE) {
    const s = sides(t);
    check(s.light, `${t.name}, light`); check(s.dark, `${t.name}, dark`);
    assert.ok(contrast(s.light.page, '#000000') > 15 && contrast(s.dark.page, '#ffffff') > 14, `${t.name}: light is light and dark is dark`);
    for (const { key } of SEEDS) assert.ok(isHex(t.light[key]) && isHex(t.dark[key]));
  }
});

test('whatever colours are chosen, the text can be read', () => {
  let seed = 7; const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < 400; i++) {
    const any = () => Object.fromEntries(SEEDS.map(({ key }) => [key, `#${Math.floor(random() * 0xffffff).toString(16).padStart(6, '0')}`]));
    const s = sides({ key: 'own', light: any(), dark: any() });
    check(s.light, `random ${i}`); check(s.dark, `random ${i}`);
  }
});

test('own themes start from any theme, and only they can be changed', () => {
  const before = JSON.stringify(BASE), one = copyOf(find('ocean', []), [], 1);
  assert.equal(one.name, 'My Ocean'); assert.ok(!isBase(one.key)); assert.deepEqual(one.light, find('ocean', []).light);
  let own = [one]; const two = copyOf(find('ocean', own), own, 2); own.push(two);
  assert.equal(two.name, 'My Ocean 2');
  own = changed(own, one.key, { light: { accent: '#ff0000' } });
  assert.equal(find(one.key, own).light.accent, '#ff0000');
  assert.equal(find(one.key, own).light.page, one.light.page, 'the other colours stay');
  const three = copyOf(find(one.key, own), own, 3); own.push(three);
  assert.equal(three.light.accent, '#ff0000', 'an own theme can be the base of another');
  assert.equal(three.from, 'My Ocean');
  own = changed(own, 'ocean', { light: { accent: '#00ff00' } });
  assert.equal(JSON.stringify(BASE), before, 'the base themes stay as they are');
  assert.equal(find('gone', own).key, 'pico', 'a deleted theme falls back');
  for (let i = 10; i < 210; i++) own.push(copyOf(find('berry', own), own, i));
  assert.equal(new Set(own.map((t) => t.name)).size, own.length, 'as many as you like, each with a name of its own');
});

test('colours survive the way to the sliders and back', () => {
  for (const c of ['#000000', '#ffffff', '#808080', '#0e5a5e', '#ffc93c', '#ff0000', '#00ff00', '#0000ff', '#7a1f3a']) assert.equal(fromHsl(toHsl(c)), c);
});

test('every theme has a background in a colour of its own, and cards that stand out from it', () => {
  const pages = new Set();
  for (const t of BASE) {
    const { light, dark } = sides(t);
    if (t.key === 'contrast') { assert.equal(light.page, '#ffffff'); assert.equal(dark.page, '#000000'); continue; } // high contrast stays black and white
    for (const [side, c] of [['light', light], ['dark', dark]]) {
      const { s, l } = toHsl(c.page);
      assert.ok(s >= 0.15, `${t.key} ${side}: the background ${c.page} has hardly any colour`);
      assert.ok(side === 'light' ? l >= 0.86 && l <= 0.96 : l >= 0.07 && l <= 0.2, `${t.key} ${side}: the background ${c.page} is too ${side === 'light' ? 'white or too dark' : 'black or too light'}`);
      assert.ok(contrast(c.page, c.panel) >= 1.08, `${t.key} ${side}: cards do not stand out`);
      assert.notEqual(c.page, c.panel);
      pages.add(c.page);
    }
  }
  assert.equal(pages.size, 2 * (BASE.length - 1)); // no two themes share a background
});
