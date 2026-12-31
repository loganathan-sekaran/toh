// Goes through something that has pages, one after the other, and looks at each of them: an onboarding, a wizard, an explanation, a slide show.
//   node pages.js URL "Next" OUT_DIR [WIDTHxHEIGHT ...]       the second is how the name of the button begins
// For each page: the faults of walk.js, how much of it is hidden below the fold, and a picture. After the last one it waits, and says
// whether anything on the screen moves: a player or a training that should run and does not is a fault that a picture never shows.
const fs = require('fs'), path = require('path');
const { audit, close, open } = require('./walk');

const hidden = (page) => page.evaluate(() => Math.max(0, ...[...document.querySelectorAll('body *')].filter((e) => e.getClientRects().length && /auto|scroll/.test(getComputedStyle(e).overflowY)).map((e) => e.scrollHeight - e.clientHeight), document.documentElement.scrollHeight - innerHeight));
const words = (page) => page.evaluate(() => document.body.innerText);
// Whether the picture or the words change within `ms`. The pace of what is watched decides how long to wait: too short a look is a fault of the tester.
async function moves(page, ms = 5000) {
  const text = await words(page), look = (await page.screenshot()).toString('base64');
  for (let waited = 0; waited < ms; waited += 500) { await page.waitForTimeout(500); if (await words(page) !== text || (await page.screenshot()).toString('base64') !== look) return true; }
  return false;
}
async function pages(who, next, { most = 40, see = async () => {} } = {}) {
  const { page } = who, seen = [], begins = new RegExp(`^${next.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`);
  for (let k = 0; k < most; k++) {
    who.where = `page ${k + 1}`;
    for (const what of await audit(page)) who.fault(what);
    const text = await words(page); if (seen.some((s) => s.text === text)) who.fault('looks the same as an earlier page');
    seen.push({ text, hidden: await hidden(page) }); await see(k, page);
    const button = page.getByRole('button', { name: begins }).filter({ visible: true }).first();
    if (!(await button.count()) || !(await button.isEnabled())) break;
    try { await button.click({ timeout: 2500 }); } catch (error) { who.fault(`"${next}" cannot be tapped`); break; }
    await page.waitForTimeout(500);
  }
  return seen;
}

module.exports = { moves, pages };
if (require.main === module) (async () => {
  const [url, next, out, ...sizes] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  for (const size of sizes.length ? sizes : ['390x844', '320x568', '844x390']) {
    const who = await open(url, { name: size, size: size.split('x').map(Number) }), seen = await pages(who, next, { see: (k, page) => page.screenshot({ path: path.join(out, `${size}-${String(k + 1).padStart(2, '0')}.png`) }) });
    console.log(`${size}: ${seen.length} pages, ${seen.filter((s) => s.hidden > 0).length} need scrolling (up to ${Math.max(0, ...seen.map((s) => s.hidden))} points), ${await moves(who.page) ? 'something moves' : 'nothing moves'} at the end`);
    // the same finding on several pages is one line
    const found = new Map(); for (const { where, what } of who.faults) found.set(what, [...(found.get(what) || []), where]);
    for (const [what, at] of found) console.log(`   ${at[0]}${at.length > 1 ? ` and ${at.length - 1} more` : ''} | ${what}`);
    await who.context.close();
  }
  await close();
})();
