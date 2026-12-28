// More than one person on the same device. Each profile has values of its own. The first one keeps
// the names from before there were profiles, so what someone had already is theirs.
const FIRST = 'first', PREFIX = 'ai-tutor:';
const PERSONAL = ['settings', 'lab', 'learner', 'journey', 'progress', 'quizzes', 'challenges', 'labs', 'drafts', 'reads', 'tries'];
const storageKey = (name, id) => (PERSONAL.includes(name) && id !== FIRST ? `${PREFIX}p-${id}:${name}` : PREFIX + name);

// { active, list, before }: who is using the app, everybody, and who was before a new one was added.
const ALONE = { active: FIRST, list: [FIRST], before: null };
function sound(saved) {
  if (!saved || !Array.isArray(saved.list)) return ALONE;
  const list = [...new Set(saved.list.filter((id) => typeof id === 'string' && /^[a-z0-9]+$/.test(id)))];
  return list.length === 0 ? ALONE : { active: list.includes(saved.active) ? saved.active : list[0], list, before: list.includes(saved.before) ? saved.before : null };
}
const added = (p, id) => (p.list.includes(id) ? p : { active: id, list: [...p.list, id], before: p.active });
const switched = (p, id) => (p.list.includes(id) ? { ...p, active: id, before: null } : p);
// The last one cannot be taken away. If the one in use goes, the one before it comes back.
function removed(p, id) {
  if (p.list.length < 2 || !p.list.includes(id)) return p;
  const list = p.list.filter((x) => x !== id);
  return { list, active: p.active !== id ? p.active : list.includes(p.before) ? p.before : list[Math.max(0, p.list.indexOf(id) - 1)], before: null };
}

module.exports = { ALONE, FIRST, PERSONAL, PREFIX, added, removed, sound, storageKey, switched };
