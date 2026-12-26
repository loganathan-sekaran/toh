// Turns the voices a device reports into a short list a person can choose from.

const REGIONS = { US: 'American', GB: 'British', IN: 'Indian', AU: 'Australian', NG: 'Nigerian', IE: 'Irish', ZA: 'South African', CA: 'Canadian', NZ: 'New Zealand', KE: 'Kenyan', SG: 'Singaporean', PH: 'Filipino', TZ: 'Tanzanian', HK: 'Hong Kong' };

// The lessons are in English, so only English voices can read them properly.
// Phones report codes such as "en-in-x-ena-network" for a name. Those become
// "Indian English 1". Voices with real names, such as "Samantha", keep them.
function listVoices(found) {
  const seen = new Set(), counts = {};
  return found
    .filter((v) => v && v.identifier && /^en([-_]|$)/i.test(v.language || '') && !seen.has(v.identifier) && seen.add(v.identifier))
    .map((v) => {
      const region = ((v.language.split(/[-_]/)[1] || '')).toUpperCase();
      return { ...v, accent: REGIONS[region] ? `${REGIONS[region]} English` : 'English', online: v.localService === false || /network/i.test(v.identifier) };
    })
    .sort((a, b) => a.accent.localeCompare(b.accent) || a.online - b.online || a.identifier.localeCompare(b.identifier))
    .map((v) => {
      const coded = !v.name || v.name === v.identifier || /^en[-_]/i.test(v.name);
      counts[v.accent] = (counts[v.accent] || 0) + 1;
      return { id: v.identifier, name: coded ? `${v.accent} ${counts[v.accent]}` : v.name, about: [coded ? null : v.accent, v.online ? 'needs internet' : 'works offline'].filter(Boolean).join(', ') };
    });
}

// How fast the tutor speaks, as a multiple of the device's normal speed.
const RATES = { slower: 0.75, gentle: 0.86, normal: 0.95, faster: 1.2, quick: 1.43, fastest: 1.9 };
// The same as they are written on the speed button, from slow to fast.
const SPEEDS = { slower: '0.8×', gentle: '0.9×', normal: '1×', faster: '1.25×', quick: '1.5×', fastest: '2×' };
const nextSpeed = (rate) => { const all = Object.keys(SPEEDS); return all[(all.indexOf(rate) + 1) % all.length]; };

// Where to go on after a pause: the start of the word at `index`, so that no word is cut. At the
// very end there is nothing left to say, and it begins again.
function wordAt(text, index) {
  let i = Math.max(0, Math.min(text.length, Math.floor(index)));
  while (i > 0 && !/\s/.test(text[i - 1])) i--;
  return text.slice(i).trim() ? i : 0;
}

// The word and the sentence at `index`, each as [start, end]. `word` is null between two words.
function spotAt(text, index) {
  let word = null, sentence = null;
  for (const m of text.matchAll(/\S+/g)) if (index >= m.index && index < m.index + m[0].length) word = [m.index, m.index + m[0].length];
  for (const m of text.matchAll(/\S.*?(?:[.!?]+["']?(?=\s|$)|$)/gs)) if (index >= m.index && index <= m.index + m[0].length) sentence = [m.index, m.index + m[0].length];
  return { word, sentence };
}

// Where the sentences of an idea begin in the spoken text. The title, with a greeting before it,
// is the first of them. `words` are the idea's own words, at the end of the text.
function stopsOf(text, words) {
  const start = text.length - words.length, out = [0];
  for (const m of words.matchAll(/\S.*?(?:[.!?]+["']?(?=\s|$)|$)/gs)) if (start + m.index > 0) out.push(start + m.index);
  return out;
}
// The beginning of the sentence before (-1) or after (1) the one at `index`. Before the first
// comes -1, for the idea before, and after the last comes null: the idea is over.
function stopBeside(stops, index, by) {
  let now = 0;
  while (now + 1 < stops.length && stops[now + 1] <= index) now++;
  return now + by >= stops.length ? null : now + by < 0 ? -1 : stops[now + by];
}

module.exports = { SPEEDS, nextSpeed, stopBeside, stopsOf, spotAt, wordAt, listVoices, RATES };
