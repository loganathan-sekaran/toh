const test = require('node:test');
const assert = require('node:assert');
const { NAME, find, newerThere, read, remove, save, when } = require('../core/drive');

// A stand-in for Google Drive: one folder of files, and a record of what was asked.
function drive(files = []) {
  const asked = [];
  let clock = Date.parse('2026-12-27T10:00:00Z');
  const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => body });
  const ask = async (url, options = {}) => {
    asked.push({ url, method: options.method || 'GET', headers: options.headers, body: options.body });
    if (options.headers.Authorization !== 'Bearer good') return { ok: false, status: 401 };
    const id = (url.match(/files\/([^?]+)/) || [])[1];
    if (options.method === 'DELETE') { const i = files.findIndex((f) => f.id === id); if (i < 0) return { ok: false, status: 404 }; files.splice(i, 1); return ok({}); }
    if (options.method === 'PATCH') { const f = files.find((x) => x.id === id); if (!f) return { ok: false, status: 404 }; clock += 60000; f.text = options.body; f.modifiedTime = new Date(clock).toISOString(); return ok({ id: f.id, modifiedTime: f.modifiedTime }); }
    if (options.method === 'POST') { clock += 60000; const text = options.body.split('\r\n\r\n')[2].split('\r\n--')[0]; const f = { id: `file${files.length + 1}`, text, modifiedTime: new Date(clock).toISOString(), head: JSON.parse(options.body.split('\r\n\r\n')[1].split('\r\n--')[0]) }; files.push(f); return ok({ id: f.id, modifiedTime: f.modifiedTime }); }
    if (id) { const f = files.find((x) => x.id === id); return f ? ok(f.text) : { ok: false, status: 404 }; }
    return ok({ files: files.map((f) => ({ id: f.id, modifiedTime: f.modifiedTime })) });
  };
  return { ask, asked, files };
}

test('the first save makes one file in the folder of the app, and the next ones write over it', async () => {
  const d = drive();
  assert.equal(await find(d.ask, 'good'), null);
  const first = await save(d.ask, 'good', '{"a":1}');
  assert.equal(d.files.length, 1);
  assert.deepEqual(d.files[0].head, { name: NAME, parents: ['appDataFolder'] });
  assert.equal(d.files[0].text, '{"a":1}');
  const second = await save(d.ask, 'good', '{"a":2}');
  assert.equal(d.files.length, 1); // never a second file
  assert.equal(second.id, first.id);
  assert.ok(new Date(second.at) > new Date(first.at));
  assert.equal(await read(d.ask, 'good', second.id), '{"a":2}');
  assert.deepEqual(await find(d.ask, 'good'), second);
  // only the hidden folder of the app is ever looked into, and every call carries the token
  assert.ok(d.asked.filter((a) => a.method === 'GET' && !/files\//.test(a.url)).every((a) => a.url.includes('spaces=appDataFolder')));
  assert.ok(d.asked.every((a) => a.headers.Authorization === 'Bearer good'));
  await remove(d.ask, 'good', second.id);
  assert.equal(await find(d.ask, 'good'), null);
});

test('what goes wrong is said in plain words', async () => {
  const d = drive();
  await assert.rejects(() => find(d.ask, 'stale'), (e) => e.again === true && /sign in again/.test(e.message));
  await assert.rejects(() => read(d.ask, 'good', 'nothing'), (e) => e.status === 404 && /gone/.test(e.message));
  await assert.rejects(() => find(async () => { throw new Error('offline'); }, 'good'), (e) => e.offline === true && /No connection/.test(e.message));
  await assert.rejects(() => find(async () => ({ ok: false, status: 500 }), 'good'), /did not answer as expected \(500\)/);
});

test('a backup written elsewhere since this device last saw it is noticed', () => {
  assert.equal(newerThere(null, null), false);
  assert.equal(newerThere({ at: '2026-12-27T10:00:00Z' }, null), true); // never seen by this device
  assert.equal(newerThere({ at: '2026-12-27T10:00:00Z' }, '2026-12-27T10:00:00Z'), false);
  assert.equal(newerThere({ at: '2026-12-27T10:05:00Z' }, '2026-12-27T10:00:00Z'), true);
  assert.equal(newerThere({ at: '2026-12-27T09:00:00Z' }, '2026-12-27T10:00:00Z'), false);
  assert.match(when('2026-12-27T10:05:00Z'), /^\d+ December 2026, \d\d:\d\d$/);
  assert.equal(when('nonsense'), '');
});
