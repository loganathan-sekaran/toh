// Puts many screenshots on one page, to look them all over at once:  node sheet.js OUT.png COLUMNS WIDTH picture.png [more.png ...]
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

async function sheet(out, columns, width, files) {
  const browser = await chromium.launch(), page = await browser.newPage({ viewport: { width: columns * (width + 8), height: 600 } });
  const one = (file) => `<figure style="margin:4px;width:${width}px"><img style="width:100%;display:block" src="data:image/png;base64,${fs.readFileSync(file).toString('base64')}"><figcaption style="font:12px sans-serif">${path.basename(file, '.png').replace(/[<&]/g, '')}</figcaption></figure>`;
  await page.setContent(`<body style="margin:0;display:flex;flex-wrap:wrap;align-items:flex-start;background:#fff">${files.map(one).join('')}</body>`);
  await page.screenshot({ path: out, fullPage: true }); await browser.close();
}
module.exports = { sheet };
if (require.main === module) { const [out, columns, width, ...files] = process.argv.slice(2); sheet(out, Number(columns), Number(width), files); }
