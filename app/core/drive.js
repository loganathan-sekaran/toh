// The backup in Google Drive: one file in the app's own hidden folder there ("appDataFolder"), which
// is all the app is allowed to see of the Drive. Everything goes through `ask`, a function like fetch,
// so that this can be tested without a network. `token` is the access token of the signed-in account.
const NAME = 'easy-learn-ai-backup.json', API = 'https://www.googleapis.com/drive/v3/files', UPLOAD = 'https://www.googleapis.com/upload/drive/v3/files';

// What went wrong, in words for the learner. 401 and 403 mean that the sign-in is no longer good.
function fault(status) {
  if (status === 401 || status === 403) return { again: true, message: 'Google asks you to sign in again.' };
  if (status === 404) return { message: 'The backup in your Drive is gone.' };
  return { message: `Google Drive did not answer as expected (${status}).` };
}
async function call(ask, token, url, options = {}) {
  let answer;
  try { answer = await ask(url, { ...options, headers: { Authorization: `Bearer ${token}`, ...options.headers } }); } catch (e) { throw Object.assign(new Error('No connection to Google Drive.'), { offline: true }); }
  if (!answer.ok) { const f = fault(answer.status); throw Object.assign(new Error(f.message), { status: answer.status, again: !!f.again }); }
  return answer;
}

// The backup that is in the Drive: { id, at } with the time it was last written, or null when there is none.
async function find(ask, token) {
  const query = `spaces=appDataFolder&q=${encodeURIComponent(`name = '${NAME}'`)}&fields=${encodeURIComponent('files(id,modifiedTime)')}&orderBy=${encodeURIComponent('modifiedTime desc')}&pageSize=1`;
  const { files = [] } = await (await call(ask, token, `${API}?${query}`)).json();
  return files[0] ? { id: files[0].id, at: files[0].modifiedTime } : null;
}
// Its text.
const read = async (ask, token, id) => (await call(ask, token, `${API}/${encodeURIComponent(id)}?alt=media`)).text();

// Writes the backup: over the one that is there, or as a new file. Returns { id, at }.
async function write(ask, token, text, id) {
  const fields = `fields=${encodeURIComponent('id,modifiedTime')}`;
  if (id) {
    const saved = await (await call(ask, token, `${UPLOAD}/${encodeURIComponent(id)}?uploadType=media&${fields}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: text })).json();
    return { id: saved.id, at: saved.modifiedTime };
  }
  const edge = 'easy-learn-ai-part', head = JSON.stringify({ name: NAME, parents: ['appDataFolder'] });
  const body = `--${edge}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n${head}\r\n--${edge}\r\nContent-Type: application/json\r\n\r\n${text}\r\n--${edge}--`;
  const saved = await (await call(ask, token, `${UPLOAD}?uploadType=multipart&${fields}`, { method: 'POST', headers: { 'Content-Type': `multipart/related; boundary=${edge}` }, body })).json();
  return { id: saved.id, at: saved.modifiedTime };
}
// Saves the backup wherever it belongs: finds the file first, so that there is only ever one.
async function save(ask, token, text) {
  const there = await find(ask, token);
  return write(ask, token, text, there && there.id);
}
const remove = async (ask, token, id) => { await call(ask, token, `${API}/${encodeURIComponent(id)}`, { method: 'DELETE' }); };

// Whether the backup in the Drive was written by someone else since this device last saw it: another
// phone, most likely. `seen` is the time this device last wrote or read it.
const newerThere = (there, seen) => !!there && (!seen || new Date(there.at).getTime() > new Date(seen).getTime() + 1000);

// "27 December 2026, 19:30" from a time as Drive writes it.
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
function when(at) {
  const d = new Date(at);
  return Number.isNaN(d.getTime()) ? '' : `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}, ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

module.exports = { NAME, find, newerThere, read, remove, save, when, write };
