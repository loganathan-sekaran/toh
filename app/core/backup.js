// A backup of everything the app remembers: all profiles with their settings, progress, quizzes and what
// they made, and the themes. It is one text that can be saved as a file, kept in a drive, and read back,
// also by another installation of the app.
const { PERSONAL, sound } = require('./profiles');

const KIND = 'easy-learn-ai-backup', VERSION = 1;

// The text of a backup. `people` is { profile id: { settings, learner, journey, ... } }.
function pack(profiles, people, themes, day) {
  const kept = Object.fromEntries(profiles.list.map((id) => [id, Object.fromEntries(PERSONAL.filter((name) => people[id] && people[id][name] !== undefined).map((name) => [name, people[id][name]]))]));
  return JSON.stringify({ kind: KIND, version: VERSION, made: day, profiles: { active: profiles.active, list: profiles.list }, people: kept, themes });
}

// What a backup holds: { profiles, people, themes, made, lessons }, or { error } in plain words when the
// text is no backup of this app. Nothing in it is trusted: only known names and plain objects are kept.
function unpack(text) {
  let data;
  try { data = JSON.parse(text); } catch (e) { return { error: 'This file cannot be read. It is not a backup of Easy Learn AI.' }; }
  if (!data || data.kind !== KIND) return { error: 'This file is not a backup of Easy Learn AI.' };
  if (!(data.version >= 1 && data.version <= VERSION)) return { error: 'This backup was made by a newer version of the app. Update the app first.' };
  const profiles = sound(data.profiles), plain = (v) => !!v && typeof v === 'object' && !Array.isArray(v);
  if (!plain(data.people) || !profiles.list.every((id) => plain(data.people[id]))) return { error: 'This backup is damaged: a profile is missing in it.' };
  const people = Object.fromEntries(profiles.list.map((id) => [id, Object.fromEntries(PERSONAL.filter((name) => plain(data.people[id][name])).map((name) => [name, data.people[id][name]]))]));
  const lessons = profiles.list.reduce((sum, id) => sum + Object.keys(people[id].progress || {}).length, 0);
  return { profiles: { ...profiles, before: null }, people, themes: plain(data.themes) && Array.isArray(data.themes.own) ? { own: data.themes.own } : { own: [] }, made: typeof data.made === 'string' ? data.made : '', lessons };
}

// The name of the file: easy-learn-ai-backup-2026-12-27.json
const fileName = (day) => `${KIND}-${day}.json`;

module.exports = { fileName, pack, unpack };
