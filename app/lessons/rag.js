const { QUESTIONS, Rag } = require('../core/rag');
const { between, plain, q } = require('../quiz-tools');

const percent = (v) => `${Math.round(v * 100)}%`;
module.exports = {
  key: 'rag', clears: 'rag.notes', name: 'Looking things up', level: 6, place: 2, kind: 'RAG', test: true,
  about: 'Give the model a library. See how it finds the right note, and what happens when there is none.',
  steps: QUESTIONS.length, stepName: 'question', speed: 0, go: 'Ask 12 questions', noLuck: true,
  create: (settings) => new Rag(settings),
  defaults: { match: 'meaning', fetch: 2, honest: 'no', library: 'all' },
  settings: [
    { key: 'match', name: 'How notes are found', short: 'Finds by', options: {
      words: { name: 'Same words', about: 'Counts words that question and note share. Rare words count more.' },
      meaning: { name: 'Same meaning', about: 'Also knows that a physician is a doctor and loaves are bread. Real systems use word numbers, as in "Word meanings".' } } },
    { key: 'honest', name: 'If no note fits', short: 'If none fits', options: {
      no: { name: 'Answer anyway', about: 'Takes the closest note, however far off it is.' },
      yes: { name: 'Say "I do not know"', about: 'Answers only if the closest note is close enough.' } } },
    { key: 'fetch', name: 'Notes to fetch', short: 'Fetches', values: [1, 2, 3, 5], help: 'More notes make it likelier that the right one is there, but there is more to read each time.' },
    { key: 'library', name: 'Notes in the library', short: 'Library', values: ['half', 'all'], help: 'With half of them missing, some answers are simply not there.' },
  ],
  measures: [
    { key: 'right', name: 'Right answers', main: true, better: 'high', format: percent, share: (v) => v, about: 'Out of the questions asked so far. For the two questions the library cannot answer, only "I do not know" is right.' },
    { key: 'invented', name: 'Wrong but confident', better: 'low', format: percent, share: (v) => v, about: 'Answers that sound fine and are wrong. These do more harm than no answer at all.' },
    { key: 'words', name: 'Words to read for each question', better: 'low', format: (v) => String(Math.round(v)), share: (v) => Math.min(1, v / 60), about: 'All fetched notes have to be read each time. With a large library and long notes, this is what costs time and money.' },
  ],
  status(sim) {
    if (!sim.now) return 'The library holds 12 notes about a village called Millbury. The model has never heard of it.';
    const { question, right, answer, found } = sim.now;
    return `"${question}" ${answer === null ? 'No note is close enough, so it says that it does not know.' : `Closest note: ${percent(found[0].alike)} alike.`} ${right ? 'Right.' : 'Wrong.'}`;
  },
  watch: 'Millbury is a made-up village, so no model can know it. Above you see a question, the notes that were fetched and how alike they are, and two answers: one from memory alone, one with the notes. The answers from memory were written for this lesson, in the style of what chatbots invent.',
  diagnose(now, s, sim) {
    if (!sim.steps) return { name: 'Nothing asked yet', good: true, text: 'Press the button, then come back.' };
    if (now.right > 0.99) return { name: 'Dependable', good: true, text: 'It answers what the notes say, and says so when they say nothing.' };
    if (now.invented > 0 && s.honest === 'no') return { name: 'Answers without a source', good: false, text: 'Some questions have no fitting note, and it answers anyway from the closest one. Let it say that it does not know.' };
    if (s.match === 'words') return { name: 'Lost for words', good: false, text: 'It misses notes that say the same thing in other words, such as physician and doctor. Let it search by meaning.' };
    if (s.library === 'half') return { name: 'Gaps in the library', good: false, text: 'It can only find what is there. The cure is a better library, not a better model.' };
    return { name: 'On its way', good: true, text: 'Let it answer the rest of the questions.' };
  },
  ideas: [
    { term: 'An exam with open books', say: 'A model that answers from memory is like a student without books. It mixes things up and invents the rest. Let it look things up first, and it only has to read and repeat.', picture: { kind: 'bars', labels: ['from memory', 'with the notes'], from: [0, 0], to: [0.03, 0.83], note: 'right answers about Millbury' }, see: 'Watch: compare the two answers.' },
    { term: 'Fetch, then answer', say: 'First, search the library for notes that fit the question. Then hand those notes to the model together with the question. Then let it answer. This is called retrieval augmented generation, or rag for short.', picture: { kind: 'flow', boxes: ['question', 'search', 'notes', 'model', 'answer'], note: 'the search comes first' }, see: 'Watch: One step answers one question.' },
    { term: 'Finding by meaning', say: 'You ask for a physician, but the note says doctor. Comparing letters finds nothing. So question and notes are turned into numbers that stand for their meaning, and the closest notes are taken. The note about the doctor may fit ninety percent, and one about the baker only ten.', picture: { kind: 'dots', dots: [[0.5, 0.5, 0], [-0.6, 0.6, 6], [-0.5, -0.6, 6], [0.7, -0.6, 6]], movers: [[[-0.1, 0], [0.42, 0.42], 1]], note: 'the question lands beside the right note' }, see: 'Design: compare same words with same meaning.' },
    { term: 'How many notes?', say: 'Fetch only one, and the right one may be missing. Fetch fifty, and the model has to dig through a heap of paper, which is slow and costly. A handful is usual.', picture: { kind: 'cards', count: 12, note: 'only the closest are fetched' }, see: 'Scores: words to read for each question.' },
    { term: 'Being allowed not to know', say: 'Is there a cinema in Millbury? No note says so. A good system must be allowed to answer, I do not know. Otherwise it takes the closest note and talks nonsense with great confidence.', picture: { kind: 'flow', boxes: ['closest note', 'close enough?', 'say so'], note: 'a check before the answer' }, see: 'Design: choose what happens if no note fits.' },
    { term: 'Why people like it', say: 'New facts need no new training. You add a note, and it is known. And the model can show which note it used, so you can check it. You cannot do that with an answer from memory.', picture: { kind: 'flow', boxes: ['write a note', 'ask', 'answer', 'check the source'], note: 'known at once, and easy to check' }, see: 'Test: add a note of your own and ask about it.' },
  ],
  notes: [
    { question: 'Same words, or same meaning?', text: ['Twelve questions, two notes fetched, and answering "I do not know" allowed:'],
      bar: 'right answers', rows: [['Same words', '8 of 12', 0.667, false], ['Same meaning', '12 of 12', 1, true]],
      decision: 'Same meaning. People seldom ask in the very words of the note.', tryIt: [['Same words', { match: 'words', honest: 'yes' }]] },
    { question: 'What if the library has no answer?', text: ['Two of the twelve questions, about a cinema and a lake, are not covered by any note:'],
      bar: 'right answers', rows: [['Answer anyway', '10 of 12, and 2 confident mistakes', 0.833, false], ['Say "I do not know"', '12 of 12, no mistakes', 1, true]],
      decision: 'Let it say that it does not know. The lesson starts with the other choice, so that you see the damage first.', tryIt: [['Allow "I do not know"', { honest: 'yes' }]] },
    { question: 'How many notes should it fetch?', text: ['Searching by the same words, with "I do not know" allowed. The number of words is what has to be read for each question:'],
      bar: 'right answers', rows: [['1 note', '6 of 12, 10 words to read', 0.5, false], ['2 notes', '8 of 12, 19 words', 0.667, true], ['3 notes', '8 of 12, 29 words', 0.667, false], ['5 notes', '8 of 12, 47 words', 0.667, false]],
      decision: '2. When the search is good, one note is enough. When it is weaker, a second one saves the day. After that you only read more.', tryIt: [['Fetch 1, same words', { match: 'words', fetch: 1, honest: 'yes' }]] },
    { question: 'What is simplified here?', text: ['There is no real language model in this lesson. Once the right note has been fetched, the answer counts as right, and the note itself is shown. A real model can still misread a note.', 'The groups of words with the same meaning were written by hand. Real systems learn them from text.'],
      decision: 'The search is real and works on your own notes too. The writing of the answer is left out, because the search decides most of the success.' },
  ],
  quiz: [
    q('An exam with open books', 'Why does looking things up help a language model?', 'It can answer from a text in front of it, and not from a vague memory', 'Reading is easier than remembering.', ['It makes the network bigger', 'The network stays the same.'], ['It trains the network on the notes it finds, so that it knows them by heart afterwards', 'Nothing is trained. The notes are only read.'], ['It makes the answers longer', 'Length is not the gain. A text to answer from is.']),
    q('Fetch, then answer', 'What is the right order?', 'Question, search, notes, answer', 'The model gets question and notes together, and then writes.', ['Question, answer, search, notes', 'Then the answer would come from memory again.'], ['Answer, question, notes, search', 'There is nothing to answer before a question is asked.'], ['Search, question, answer, notes', 'A search needs the question first.']),
    q('Finding by meaning', 'You ask "Where can I hire a bike?" and the note says "Bicycles can be rented". What finds it?', 'A search by meaning', 'Hire and rent, bike and bicycle are close in meaning.', ['A search for the same words', 'They share hardly a word.'], ['A search by length', 'Length says nothing about the topic.'], ['A search by date', 'The date does not connect "hire a bike" with "rented bicycles".']),
    q('Being allowed not to know', 'No note fits the question. What is the best answer?', 'I do not know', 'An honest gap is better than a confident mistake.', ['Whatever the closest note says', 'The closest can still be far off.'], ['Something that sounds likely', 'That is exactly what the notes were meant to prevent.'], ['The answer to another question', 'That does not help the person who asked.']),
    q('Why people like it', 'The library now opens at ten. What do you have to do?', 'Change the note', 'The next question already gets the new answer.', ['Train the model again', 'That is what you save yourself.'], ['Buy a bigger model', 'A bigger model does not know Millbury either.'], ['Nothing, the model will notice', 'It cannot notice. It reads what the note says.']),
    plain('maths', (r) => { const n = between(r, 3, 6), w = between(r, 8, 15) * 10; return q('How many notes?', `Every note has ${w} words, and ${n} are fetched for each question. How many words must be read each time?`, String(n * w), `${n} notes of ${w} words each make ${n * w}.`, [String(w), 'That is a single note.'], [String(n + w), 'Multiply, do not add.'], [String(n * w * 2), 'Each note is read once, not twice.']); }),
    q('Why people like it', 'What can you do with such an answer that you cannot do with one from memory?', 'Look at the note it came from', 'So you can check whether it is true.', ['Be sure it is always right', 'The note may be wrong, or the wrong one may be fetched.'], ['Get it without a question', 'Without a question there is nothing to search for.'], ['Make it shorter', 'Any answer can be shortened. Only this one shows its source.']),
  ],
};
