// Looking things up before answering (retrieval-augmented generation). Every note and every
// question becomes a list of numbers. The closest notes are fetched, and the answer is made
// from them.
const NOTES = [
  'The library of Millbury opens at nine and closes at six.', 'On Sunday the library is shut.',
  'The swimming pool costs four coins for adults and two for children.', 'Dogs are not allowed in the swimming pool.',
  'The school bus leaves from the old bridge at eight.', 'The doctor sees patients on Monday and Thursday.',
  'The baker sells fresh bread from seven in the morning.', 'The market takes place on Saturday beside the church.',
  'The mayor of Millbury is called Ada Finch.', 'The castle was built in the year 1312.',
  'Bicycles can be rented at the station for five coins a day.', 'The village festival is held in June.',
];
// `note` is the note that holds the answer. None: the notes say nothing about it.
const QUESTIONS = [
  { ask: 'When does the library open?', note: 0, says: 'nine' }, { ask: 'Can I bring my dog to the pool?', note: 3, says: 'not allowed' },
  { ask: 'Who is the mayor?', note: 8, says: 'Ada Finch' }, { ask: 'Where does the school bus start?', note: 4, says: 'old bridge' },
  { ask: 'How much is swimming for kids?', note: 2, says: 'two' }, { ask: 'How old is the castle?', note: 9, says: '1312' },
  { ask: 'Which day can I see a physician?', note: 5, says: 'Monday' }, { ask: 'Where can I hire a bike?', note: 10, says: 'station' },
  { ask: 'When is the summer party?', note: 11, says: 'June' }, { ask: 'Is there a cinema?', note: null },
  { ask: 'Where do I buy loaves?', note: 6, says: 'baker' }, { ask: 'How deep is the lake?', note: null },
];
// Words that mean nearly the same. A real system learns this from text, as in "Word meanings".
const ALIKE = [['dog', 'dogs', 'pet'], ['kids', 'children', 'child'], ['pool', 'swimming', 'swim'], ['physician', 'doctor', 'patients'], ['hire', 'rent', 'rented'], ['bike', 'bikes', 'bicycle', 'bicycles'],
  ['party', 'festival', 'celebration'], ['summer', 'june', 'july'], ['open', 'opens'], ['shut', 'closed', 'closes'], ['old', 'year', 'built'], ['buy', 'sells', 'shop'], ['loaves', 'bread', 'baker'],
  ['start', 'leaves', 'starts'], ['much', 'costs', 'coins', 'price', 'cost'], ['day', 'monday', 'thursday', 'saturday', 'sunday'], ['allowed', 'bring', 'may'], ['see', 'sees']];
const LITTLE = new Set('the a an of is are in on at to for and i my can do does it there which where when who how from be was with by'.split(' '));
const list = (text) => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !LITTLE.has(w));

// What a model says from memory alone. It has never heard of Millbury, but it answers anyway.
const INVENTED = ['At ten in the morning, as most do.', 'Yes, on a short lead.', 'Mr. Robert Hill, since last year.', 'From the main square.', 'Three euros, I believe.', 'About five hundred years.', 'Every weekday.', 'At the garage in the main street.', 'On the first of August.', 'Yes, next to the town hall.', 'At the supermarket.', 'About twelve metres.'];

class Rag {
  constructor(settings) {
    this.settings = settings; this.steps = 0; this.log = [];
    this.notes = [...NOTES, ...(settings.own || [])]; this.available = this.notes.map((_, i) => settings.library !== 'half' || i % 2 === 0 || i >= NOTES.length);
    this.count(); this.now = null;
  }
  add(note) { this.notes.push(note); this.available.push(true); this.count(); }

  // Rare words say more about a note than common ones.
  count() { const n = {}; this.notes.forEach((t) => new Set(this.parts(t)).forEach((w) => { n[w] = (n[w] || 0) + 1; })); this.rare = (w) => Math.log((this.notes.length + 1) / ((n[w] || 0) + 0.5)); }
  parts(text) { const w = list(text); return this.settings.match === 'words' ? w : w.map((x) => { const k = ALIKE.findIndex((g) => g.includes(x)); return k < 0 ? x : `~${k}`; }); }
  // How alike a question and a note are, from 0 to 1.
  alike(a, b) {
    const x = [...new Set(this.parts(a))], y = new Set(this.parts(b)), size = (l) => Math.sqrt(l.reduce((s, w) => s + this.rare(w) ** 2, 0));
    const shared = x.filter((w) => y.has(w)).reduce((s, w) => s + this.rare(w) ** 2, 0);
    return shared ? shared / (size(x) * size([...y])) : 0;
  }

  // Fetch the closest notes and answer from the best of them.
  ask(question) {
    const found = this.notes.map((text, i) => ({ i, text, alike: this.available[i] ? this.alike(question, text) : 0 })).filter((n) => this.available[n.i]).sort((a, b) => b.alike - a.alike).slice(0, this.settings.fetch);
    const top = found[0], sure = top && top.alike >= (this.settings.honest === 'yes' ? 0.15 : 0);
    return { question, found, answer: sure ? top.text : null };
  }

  step() {
    const at = this.steps, e = QUESTIONS[at], r = this.ask(e.ask);
    const fetched = e.note !== null && r.found.some((n) => n.i === e.note && n.alike > 0);
    // Reading: with several notes in hand, it uses the one that really answers.
    const right = e.note === null ? r.answer === null : fetched;
    const answer = right && e.note !== null ? this.notes[e.note] : r.answer;
    this.now = { ...r, answer, right, truth: e.note === null ? null : NOTES[e.note], memory: INVENTED[at], gap: r.answer === null && e.note !== null && !fetched };
    this.log.push({ right, invented: !right && answer !== null, words: r.found.reduce((s, n) => s + n.text.split(' ').length, 0) });
    this.steps++; if (this.steps === QUESTIONS.length) this.finished = true;
  }
  scores() { const n = this.log.length || 1, share = (f) => this.log.filter(f).length / n; return { right: share((l) => l.right), invented: share((l) => l.invented), words: this.log.reduce((s, l) => s + l.words, 0) / n }; }
}

module.exports = { Rag, NOTES, QUESTIONS };
