// The tour at the start. It asks first whether it is wanted, with or without the voice. Then come
//   STEPS  a few short pages that say what is in the app, each with the pictures the app itself uses,
//   GUIDE  the controls themselves, one after the other, each lit up where it stands on the screen:
//          first on the home screen, then in a lesson that is opened for it,
// and a last page. Every page and every control is read aloud like a lesson, unless the tour is muted.
// Professor Pico speaks all of it himself, as he does in the lessons: first who he is, then his tour.
const ASK = { title: 'Shall I show you around?', text: 'Hello, I am Professor Pico. I can give you a short tour of what is in this app and where its controls are. It takes about two minutes.' };
const { spotAt } = require('./voices');

const STEPS = [
  { key: 'pico', pico: 'wave', title: 'I am Professor Pico',
    text: 'I am your teacher here. I explain every lesson, I read the quiz to you, and I cheer when you get it right. Come along, I will show you around.' },
  { key: 'network', icons: ['emblem0', 'lock', 'star'], title: 'Lessons, layer by layer',
    text: 'On the Network page I show every lesson as a neuron in a network. A lesson opens when the one before it has its star. On the Today page I show you the lesson to go on with.' },
  { key: 'lesson', icons: ['ideas', 'watch', 'test'], title: 'Inside a lesson',
    text: 'I explain each idea with a moving scene. You can pause me, go back and change my speed. In many lessons a small model trains on your phone while you watch, and you can try it yourself.' },
  { key: 'quiz', icons: ['quiz', 'star', 'challenge'], title: 'Quiz, stars and the deep dive',
    text: 'I end each lesson with a quiz. It earns up to three stars, and you can take it again for more. In the deep dive quiz I ask harder questions, and it pays double points.' },
  { key: 'counters', icons: ['streak', 'points', 'star', 'badges'], title: 'Your counters at the top',
    text: 'I count your days in a row, your points, stars and badges at the top of the home screen. Points fly in as you earn them. Tap the counters to see all your progress and your certificates.' },
  { key: 'mix', icons: ['bookmark', 'reminder', 'goals'], title: 'Coming back each day',
    text: 'In Fine-tuning I bring back the questions you missed. Bookmarks keep ideas you want to see again. A daily goal and a reminder from me help you keep your streak.' },
  { key: 'sound', icons: ['voice', 'mute', 'captions'], title: 'Voice, sound and captions',
    text: 'The speaker button on the home screen mutes me and every sound with one press, and the next press brings us back. Captions show every word I say. In a quiz, tap the speaker and I read the question to you.' },
  { key: 'settings', icons: ['settings', 'look', 'cloud'], title: 'Make it yours',
    text: 'In Settings you tell me your name and level, and choose themes, colours and my voice. Others who share this phone get profiles of their own. Sign in with Google there to keep your progress safe in your Drive.' },
];

// The controls that are shown in their place. `spot` is the name the control is known by (see spots.js),
// `where` the screen it is on, `tab` the part of a lesson it is in when that is not its ideas, and `inside` the name of what it scrolls in, if it does: then the page is
// moved until the control is in view.
const GUIDE = [
  { spot: 'counters', where: 'home', title: 'Your counters', text: 'Days in a row, points, stars and badges. Tap them to see all your progress.' },
  { spot: 'mute', where: 'home', title: 'Mute', text: 'One press turns every sound off. The next press brings it back.' },
  { spot: 'settings', where: 'home', title: 'Settings', text: 'Your name and level, the themes, the voice, reminders and the backup are in here.' },
  { spot: 'pages', where: 'home', title: 'Today and Network', text: 'Today shows what to do next. Network shows every lesson, layer by layer. Tap one, or swipe sideways.' },
  { spot: 'progress', where: 'home', inside: 'home-view', title: 'Your progress', text: 'How far you are, and your goal for today. Tap it for your badges and certificates.' },
  { spot: 'next', where: 'home', inside: 'home-view', title: 'Your next lesson', text: 'Tap this card to open the lesson I have ready for you next.' },
  { spot: 'lesson-back', where: 'lesson', title: 'Back to the lessons', text: 'This brings you back to the home screen. The lesson remembers where you were.' },
  { spot: 'lesson-controls', where: 'lesson', title: 'While I explain', text: 'Here you show all my words, bookmark an idea, and switch the captions or my voice.' },
  { spot: 'lesson-tabs', where: 'lesson', title: 'The parts of a lesson', text: 'Ideas explains, Quiz tests you and earns stars, and Lab lets you practise by hand. Some lessons have more.' },
  { spot: 'read-aloud', where: 'lesson', tab: 'quiz', title: 'Reading a quiz aloud', text: 'This speaker reads a question to you. Tap it while I read, and I stay silent from then on. Beside it you set my speed.' },
  { spot: 'lesson-counters', where: 'lesson', title: 'Counted while you learn', text: 'I show your streak and your points here too. Points fly in as you earn them.' },
];
const END = { title: 'You are ready', text: 'That is all from me for now. You can take my tour again at any time: Settings, You, Tour of the app.' };

// The whole tour as one row of stops: the pages, the controls, and the last page.
const STOPS = [...STEPS.map((step) => ({ kind: 'page', ...step })), ...GUIDE.map((step) => ({ kind: 'spot', ...step })), { kind: 'end', key: 'end', pico: 'cap', ...END }];
// Where a press leads: the number of the next stop, or null when the tour is over.
const after = (at, by) => { const to = at + by; return to >= STOPS.length ? null : Math.max(0, to); };
// What is read aloud at a stop.
const spoken = (stop) => `${stop.title}. ${stop.text}`;
// What is marked while a stop is read aloud. `index` is the place in what is spoken (see `spoken`): the
// title comes first, then the text. Says whether the title is being read, and cuts the text into
// pieces: { text, mark }, where `mark` is 'word' for the word being said, 'sentence' for the rest of
// its sentence, and null for what is not being read. With no index nothing is marked.
function markedAt(stop, index, exact = true) {
  const start = stop.title.length + 2, words = stop.text;
  if (index === null || index === undefined) return { title: false, pieces: [{ text: words, mark: null }] };
  if (index < start) return { title: true, pieces: [{ text: words, mark: null }] };
  const { word, sentence } = spotAt(words, index - start), said = exact ? word : null;
  const cuts = [...new Set([0, words.length, ...(sentence || []), ...(said || [])])].sort((a, b) => a - b);
  const pieces = cuts.slice(0, -1).map((from, k) => ({ text: words.slice(from, cuts[k + 1]), mark: said && from === said[0] ? 'word' : sentence && from >= sentence[0] && from < sentence[1] ? 'sentence' : null }));
  return { title: false, pieces };
}
// Which screen a stop needs behind it: the home screen, or a lesson.
const sceneOf = (stop) => (stop && stop.kind === 'spot' && stop.where === 'lesson' ? 'lesson' : 'home');
// Where the words about a control go, on a screen `wide` by `tall`, for a card of the size `card`
// ({ width, height }): under the control where there is room, else above it, else beside it, as on a
// phone held on its side. Where nothing fits, under or above, whichever has more room. The card always
// stays on the screen. Without a control it stands in the middle. Gives { side, left, top }.
function captionPlace(rect, wide, tall, card, gap = 14, edge = 8) {
  const fit = (v, room) => Math.round(Math.max(edge, Math.min(v, room - edge)));
  if (!rect) return { side: 'middle', left: fit((wide - card.width) / 2, wide - card.width), top: fit((tall - card.height) / 2, tall - card.height) };
  const below = tall - (rect.y + rect.height), above = rect.y, right = wide - (rect.x + rect.width), left = rect.x, needs = card.height + gap + edge, across = card.width + gap + edge;
  const side = below >= needs ? 'below' : above >= needs ? 'above' : right >= across ? 'right' : left >= across ? 'left' : below >= above ? 'below' : 'above';
  const x = side === 'right' ? rect.x + rect.width + gap : side === 'left' ? rect.x - gap - card.width : rect.x + rect.width / 2 - card.width / 2;
  const y = side === 'below' ? rect.y + rect.height + gap : side === 'above' ? rect.y - gap - card.height : rect.y + rect.height / 2 - card.height / 2;
  return { side, left: fit(x, wide - card.width), top: fit(y, tall - card.height) };
}
// Whether the tour comes by itself: once for each learner, when they are known and the home screen is free.
const due = (learner, free) => !!free && !!learner && learner.toured !== true;

module.exports = { ASK, END, GUIDE, STEPS, STOPS, after, captionPlace, due, markedAt, sceneOf, spoken };
