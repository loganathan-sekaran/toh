// Opens a web app as each persona, taps through it and looks at every screen for faults.
//   node walk.js URL personas.json OUT_DIR         needs Playwright with Chromium
// As a module: const { open, audit, tapAll } = require('./walk')
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

let browser;
async function open(url, { name = 'somebody', size = [390, 844], storage = {}, textScale = 1 } = {}) {
  browser = browser || await chromium.launch();
  const context = await browser.newContext({ viewport: { width: size[0], height: size[1] }, hasTouch: true });
  // what the app knows about this person, before its first line runs
  await context.addInitScript((kept) => { for (const [key, value] of Object.entries(kept)) if (localStorage.getItem(key) === null) localStorage.setItem(key, typeof value === 'string' ? value : JSON.stringify(value)); }, storage);
  const page = await context.newPage(), faults = [], who = { name, page, context, faults, where: 'start' };
  who.fault = (what) => { const one = { name, where: who.where, what }; if (!faults.some((f) => f.what === what && f.where === one.where)) { faults.push(one); return true; } return false; };
  page.on('pageerror', (error) => who.fault(`exception: ${error.message.slice(0, 300)}`));
  page.on('console', (message) => { if (message.type() === 'error') who.fault(`console: ${message.text().slice(0, 200)}`); });
  page.on('response', (response) => { if (response.status() >= 400) who.fault(`${response.status()} ${response.url()}`); });
  await page.goto(url); await page.waitForTimeout(1500);
  if (textScale !== 1) await page.addStyleTag({ content: `html{zoom:${textScale}}` });
  return who;
}

// Everything on the screen that a person would trip over, as a list of texts.
const audit = (page, smallest = 34) => page.evaluate((least) => {
  const W = innerWidth, H = innerHeight, bad = [];
  const seen = (e) => { for (let x = e; x && x !== document.body; x = x.parentElement) { const s = getComputedStyle(x); if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity) < 0.05 || x.getAttribute('aria-hidden') === 'true') return false; } return true; };
  // the part of an element that its scrolling and clipping parents leave
  const clip = (e) => { const r = e.getBoundingClientRect(), b = { l: Math.max(0, r.left), t: Math.max(0, r.top), r: Math.min(W, r.right), b: Math.min(H, r.bottom) }; for (let x = e.parentElement; x; x = x.parentElement) if (getComputedStyle(x).overflow !== 'visible') { const q = x.getBoundingClientRect(); b.l = Math.max(b.l, q.left); b.t = Math.max(b.t, q.top); b.r = Math.min(b.r, q.right); b.b = Math.min(b.b, q.bottom); } return b; };
  const texts = [...document.querySelectorAll('body *')].filter((e) => !['SCRIPT', 'STYLE'].includes(e.tagName) && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()) && e.getClientRects().length && seen(e));
  for (const e of texts) {
    const words = (e.innerText || '').trim().slice(0, 70), s = getComputedStyle(e), r = e.getBoundingClientRect();
    if (/undefined|\bNaN\b|\[object|Infinity/.test(words)) bad.push(`odd text: "${words}"`);
    if (s.overflowX !== 'visible' && s.display !== 'inline' && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 3) && !/auto|scroll/.test(s.overflowX + s.overflowY)) bad.push(`cut text: "${words}"`);
    if (r.width && r.top < H && r.bottom > 0 && (r.right > W + 1 || r.left < -1)) { let scrolls = false; for (let x = e; x; x = x.parentElement) if (/auto|scroll/.test(getComputedStyle(x).overflowX) && x.scrollWidth > x.clientWidth + 1) scrolls = true; if (!scrolls) bad.push(`off the side: "${words}"`); }
  }
  for (const e of document.querySelectorAll('button,a[href],[role=button],[role=tab],[role=radio],[role=switch],[role=checkbox]')) {
    if (!seen(e)) continue;
    const b = clip(e), r = e.getBoundingClientRect(), label = (e.getAttribute('aria-label') || e.innerText || '').trim().slice(0, 60);
    if (b.r - b.l < 8 || b.b - b.t < Math.min(20, r.height * 0.9)) continue; // scrolled away
    const top = document.elementFromPoint((b.l + b.r) / 2, (b.t + b.b) / 2);
    if (top && !e.contains(top) && !top.contains(e) && getComputedStyle(e).pointerEvents !== 'none') bad.push(`covered: "${label}" by "${(top.innerText || top.tagName).slice(0, 40)}"`);
    if (Math.min(r.width, r.height) < least && getComputedStyle(e).display !== 'inline') bad.push(`small target: "${label}" ${Math.round(r.width)}x${Math.round(r.height)}`);
    if (!label) bad.push(`a control without a name: ${e.outerHTML.slice(0, 80)}`);
  }
  for (const picture of document.images) if (picture.complete && !picture.naturalWidth) bad.push(`broken picture: ${picture.src.slice(0, 120)}`);
  // texts that lie on each other
  const leaves = texts.filter((e) => !texts.some((x) => x !== e && e.contains(x))).map((e) => { const g = document.createRange(); g.selectNodeContents(e); const r = g.getBoundingClientRect(), c = clip(e); return { e, l: Math.max(r.left, c.l), t: Math.max(r.top, c.t), r: Math.min(r.right, c.r), b: Math.min(r.bottom, c.b) }; }).filter((b) => b.r - b.l > 4 && b.b - b.t > 6);
  for (let i = 0; i < leaves.length; i++) for (let j = i + 1; j < leaves.length; j++) { const a = leaves[i], b = leaves[j]; if (Math.min(a.r, b.r) - Math.max(a.l, b.l) > 6 && Math.min(a.b, b.b) - Math.max(a.t, b.t) > 6) bad.push(`overlap: "${a.e.innerText.slice(0, 40)}" and "${b.e.innerText.slice(0, 40)}"`); }
  return [...new Set(bad)];
}, smallest);

// Taps what can be tapped, each thing once on each screen, wherever that leads. `skip` leaves some out.
async function tapAll(who, { most = 40, skip = /delete|remove|sign out|log out|reset|buy|pay/i, look = async () => {} } = {}) {
  const done = new Set(), { page } = who;
  for (let k = 0; k < most; k++) {
    who.where = ((await page.evaluate(() => (document.querySelector('h1,[role=heading]') || document.body).innerText)) || '').trim().split('\n')[0].slice(0, 50);
    for (const what of await audit(page)) if (who.fault(what)) await look(who, what);
    const found = page.locator('button:visible,a[href]:visible,[role=button]:visible,[role=tab]:visible,[role=radio]:visible,[role=switch]:visible'), n = await found.count();
    let next = null;
    for (let i = 0; i < n && !next; i++) {
      const one = found.nth(i), label = ((await one.getAttribute('aria-label').catch(() => '')) || (await one.innerText().catch(() => '')) || '').trim(), id = `${who.where}|${label}`;
      if (!label || done.has(id) || skip.test(label) || !(await one.isEnabled().catch(() => false))) continue;
      done.add(id); next = { one, label };
    }
    if (!next) break;
    try { await next.one.click({ timeout: 2500 }); } catch (error) { who.fault(`cannot be tapped: "${next.label.slice(0, 60)}"`); }
    await page.waitForTimeout(600);
  }
  return [...done];
}

module.exports = { audit, close: async () => { if (browser) await browser.close(); browser = null; }, open, tapAll };
if (require.main === module) (async () => {
  const [url, list, out = 'walk'] = process.argv.slice(2), all = [];
  fs.mkdirSync(out, { recursive: true });
  for (const persona of JSON.parse(fs.readFileSync(list, 'utf8'))) {
    const who = await open(url, persona);
    let shots = 0;
    const tapped = await tapAll(who, { most: persona.taps || 40, look: async ({ page, name }) => { if (shots < 12) await page.screenshot({ path: path.join(out, `${name.replace(/\W+/g, '-')}-${shots++}.png`) }); } });
    console.log(`${who.name}: ${tapped.length} taps, ${who.faults.length} findings`);
    for (const { where, what } of who.faults) console.log(`   ${where} | ${what}`);
    all.push(...who.faults); await who.context.close();
  }
  fs.writeFileSync(path.join(out, 'faults.json'), JSON.stringify(all, null, 1));
  await browser.close();
})();
