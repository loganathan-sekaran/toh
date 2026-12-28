// The tour at the start: a few short pages that say what is in the app and where its controls are.
// Each page has the pictures of what it talks about, as they are drawn in the app itself.
const STEPS = [
  { key: 'hello', pico: 'wave', title: 'A quick tour',
    text: 'Here is what you will find in this app and where its buttons are. It takes about a minute. You can skip it now and take it later from Settings.' },
  { key: 'network', icons: ['emblem0', 'lock', 'star'], title: 'Lessons, layer by layer',
    text: 'The Network page shows every lesson as a neuron in a network. A lesson opens when the one before it has its star. The Today page shows the lesson to go on with.' },
  { key: 'lesson', icons: ['ideas', 'watch', 'test'], title: 'Inside a lesson',
    text: 'Professor Pico explains each idea with a moving scene. You can pause, go back and change his speed. In many lessons a small model trains on your phone while you watch, and you can try it yourself.' },
  { key: 'quiz', icons: ['quiz', 'star', 'challenge'], title: 'Quiz, stars and the deep dive',
    text: 'Each lesson ends with a quiz. It earns up to three stars, and you can take it again for more. The deep dive quiz asks harder questions and pays double points.' },
  { key: 'counters', icons: ['streak', 'points', 'star', 'badges'], title: 'Your counters at the top',
    text: 'Days in a row, points, stars and badges are counted at the top of the home screen. Points fly in as you earn them. Tap the counters to see all your progress and your certificates.' },
  { key: 'mix', icons: ['bookmark', 'reminder', 'goals'], title: 'Coming back each day',
    text: 'Fine-tuning brings back the questions you missed. Bookmarks keep ideas you want to see again. A daily goal and a reminder help you keep your streak.' },
  { key: 'sound', icons: ['voice', 'mute', 'captions'], title: 'Voice, sound and captions',
    text: 'The speaker button on the home screen mutes everything with one press, and the next press brings it back. Captions show every word Pico says. In a quiz, Read aloud reads the question to you.' },
  { key: 'settings', icons: ['settings', 'look', 'cloud'], title: 'Make it yours',
    text: 'Settings has your name and level, themes and colours, the voice, and profiles for others who share this phone. Sign in with Google there to keep your progress safe in your Drive.' },
];

// Where a press leads: the number of the next page, or null when the tour is over.
const after = (at, by) => { const to = at + by; return to >= STEPS.length ? null : Math.max(0, to); };
// Whether the tour comes by itself: once for each learner, when they are known and the home screen is free.
const due = (learner, free) => !!free && !!learner && learner.toured !== true;

module.exports = { STEPS, after, due };
