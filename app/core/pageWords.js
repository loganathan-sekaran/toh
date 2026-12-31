// What is read aloud on the pages of a lesson that are not a quiz question or a step of a lab: the explanation of a
// model, its training, its scores, its settings and the rest. Each gives one text, made of the words that the page shows.
// `sentences` puts parts together. Empty ones are left out, and one without an end gets a full stop.
const sentences = (...parts) => parts.flat(3).filter(Boolean).map((part) => String(part).replace(/\s+/g, ' ').trim()).filter(Boolean).map((part) => (/[.?!:…"]$/.test(part) ? part : `${part}.`)).join(' ');

// One page of the explanation of a model (see meet/): `words` are the words it explains, [word, meaning].
const meetWords = (page) => sentences(page.name, page.say, (page.words || []).map(([word, means]) => `${word[0].toUpperCase()}${word.slice(1)}: ${means}`));
// `measures` are { name, value, about }, as they stand on the page of the scores.
const scoreWords = ({ after, verdict, measures }) => sentences('How is it doing?', after, verdict.name, verdict.text, measures.map((m) => [`${m.name}: ${m.value}`, m.about]));
// `settings` are { name, value, help }.
const settingWords = (settings) => sentences('Change how it learns', settings.map((s) => [`${s.name}: ${s.value}`, s.help]));
// The reasons behind a lesson: the step that is open, or all the questions when none is.
const noteWords = (notes, open) => { const step = notes[open]; return step ? sentences(step.question, step.text, (step.rows || []).map(([setting, outcome]) => `${setting}: ${outcome}`), `Decision: ${step.decision}`) : sentences('Why it is built this way', notes.map((n) => n.question)); };
// A list to choose from: each with its name and how it stands.
const listWords = (title, about, items) => sentences(title, about, items.map(({ name, note }) => [name, note]));

// The page for trying a trained model: { title, about }. `steps` is how far it is trained. The pictures of the lessons show these words.
const TRY = {
  flowers: (steps) => ({ title: 'Make up a flower', about: steps ? 'Move a measurement and watch the chances.' : 'The model is not trained yet, so its answers mean nothing. Train it first.' }),
  letters: (steps) => ({ title: 'You start, it goes on', about: steps ? 'Type the beginning of a word. These are the letters it expects next.' : 'Train it first, or it only guesses.' }),
  meanings: (steps) => ({ title: 'Who is closest?', about: steps ? 'Tap a word.' : 'Train it first. Until then the places are random.' }),
  mood: (steps) => ({ title: 'Write your own', about: steps ? 'It knows words such as good, lovely, tasty, bad, boring and broken. See what it does with others.' : 'Train it first. No word has a weight yet.' }),
  nextword: (steps) => ({ title: 'Let it write', about: steps ? 'Choose a beginning. The last one is a trap.' : 'Train it first, or it only guesses.' }),
  squeeze: (steps) => ({ title: 'Invent a picture', about: steps ? 'Choose the numbers yourself. The second half of the network draws them.' : 'Train it first, or it can only draw noise.' }),
  tokens: (steps) => ({ title: 'Cut your own text', about: steps ? `With the ${steps} joins learned so far.` : 'No joins yet, so every letter stands alone.' }),
  rag: () => ({ title: 'Add a note', about: 'Write a fact it cannot know, such as "My cat is called Pixel". Then ask about it above. It is known at once, without any training.' }),
};
const testWords = (key, steps) => (TRY[key] ? sentences(TRY[key](steps).title, TRY[key](steps).about) : null);

module.exports = { TRY, listWords, meetWords, noteWords, scoreWords, sentences, settingWords, testWords };
