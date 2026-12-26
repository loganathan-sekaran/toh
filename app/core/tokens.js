// Cutting text into pieces (tokens) by byte pair encoding: start from single letters, and
// again and again join the two neighbours that stand side by side most often.
const TEXTS = {
  english: { name: 'English', about: 'A few hundred words of simple English.', text: `the farmer walked to the river and looked at the boat. the boat was small and the river was wide. in the morning the farmer was walking and singing. the singing farmer stopped and waited. the wolf was waiting too. the goat was eating the cabbage, and the farmer was shouting. there is nothing worse than a hungry goat. the children were playing in the garden. they were laughing and jumping and running. the teacher was reading an interesting story about learning. learning is playing and thinking. the more you are reading, the more you are learning. the farmer rowed over the river with the goat, then he rowed back for the wolf. the other side was greener. another boat was waiting there. the weather was changing and the wind was blowing. in the evening everything was finished. the teacher asked the children what they had learned. they answered that thinking before rowing is better than rowing without thinking. the smallest children wanted the longest stories. the kindness of the farmer was a lesson, and the hardness of the ground was another.` },
  spanish: { name: 'Spanish', about: 'The same amount of simple Spanish.', text: `el granjero caminaba hacia el rio y miraba la barca. la barca era pequena y el rio era ancho. por la manana el granjero caminaba y cantaba. el granjero cantando se paro y esperaba. el lobo estaba esperando tambien. la cabra estaba comiendo la col, y el granjero estaba gritando. no hay nada peor que una cabra hambrienta. los ninos estaban jugando en el jardin. estaban corriendo y saltando y cantando. la maestra estaba leyendo una historia interesante sobre aprender. aprender es jugar y pensar. cuanto mas lees, mas aprendes. el granjero cruzaba el rio con la cabra, luego regresaba por el lobo. el otro lado estaba mas verde. otra barca estaba esperando alli. el tiempo estaba cambiando y el viento estaba soplando. por la tarde todo estaba terminado. la maestra preguntaba a los ninos que habian aprendido. contestaban que pensar antes de remar es mejor que remar sin pensar. los ninos mas pequenos querian las historias mas largas. la bondad del granjero era una leccion, y la dureza de la tierra era otra.` },
};
const TESTS = { english: 'the teacher was walking to the garden and thinking about the river. the children were waiting for another interesting story.', spanish: 'la maestra caminaba hacia el jardin y pensaba en el rio. los ninos estaban esperando otra historia interesante.' };
const words = (text) => text.toLowerCase().match(/[a-z]+|[^a-z\s]/g) || [];

class Tokens {
  constructor(settings) {
    this.settings = settings; this.steps = 0; this.merges = [];
    this.pieces = words(TEXTS[settings.text].text).map((w) => ['_', ...w]); // _ marks where a new word starts
    this.rank = new Map(); this.letters = new Set(this.pieces.flat()); this.last = null;
  }

  // One step: join the most common pair everywhere.
  step() {
    const counts = new Map();
    for (const p of this.pieces) for (let i = 0; i + 1 < p.length; i++) { const key = `${p[i]} ${p[i + 1]}`; counts.set(key, (counts.get(key) || 0) + 1); }
    let best = null, most = 1; // a pair must turn up at least twice
    for (const [key, n] of counts) if (n > most) { most = n; best = key; }
    if (!best || this.merges.length >= this.settings.pieces) { this.finished = true; return; }
    this.rank.set(best, this.merges.length); this.merges.push(best.split(' ')); this.last = { pair: best.split(' '), count: most };
    this.pieces = this.pieces.map((p) => this.join(p, best)); this.steps++;
    if (this.merges.length >= this.settings.pieces) this.finished = true;
  }
  join(p, pair) { const out = []; for (let i = 0; i < p.length; i++) { if (i + 1 < p.length && `${p[i]} ${p[i + 1]}` === pair) { out.push(p[i] + p[i + 1]); i++; } else out.push(p[i]); } return out; }

  // Cut any text with the joins learned so far, in the order they were learned.
  cut(text) {
    return words(text).map((w) => {
      let p = ['_', ...w];
      for (;;) {
        let first = Infinity, key = null;
        for (let i = 0; i + 1 < p.length; i++) { const k = `${p[i]} ${p[i + 1]}`, r = this.rank.get(k); if (r !== undefined && r < first) { first = r; key = k; } }
        if (!key) break;
        p = this.join(p, key);
      }
      // the word mark is shown as part of the piece it begins, never as a piece of its own
      if (p[0] === '_') p = [`_${p[1]}`, ...p.slice(2)];
      return p;
    });
  }
  perWord(text) { const c = this.cut(text); return c.reduce((s, p) => s + p.length, 0) / c.length; }
  scores() { const other = this.settings.text === 'english' ? 'spanish' : 'english'; return { same: this.perWord(TESTS[this.settings.text]), other: this.perWord(TESTS[other]), list: this.letters.size + this.merges.length }; }
}

module.exports = { Tokens, TEXTS, TESTS };
