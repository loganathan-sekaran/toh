// The one button for reading a quiz question aloud. It stands at the end of the line that says which
// question this is, and has three states, shown by its picture alone:
//   idle      a speaker: read aloud is on, and he is silent just now. A press reads the question.
//   speaking  a speaker with its waves: he is reading. A press stops him, and turns read aloud off for
//             all the questions that follow, so that nobody has to stop him again at each question.
//   off       a crossed-out speaker: read aloud is off for all questions. A press turns it on again and
//             reads this one.
// `on` is the setting (kept in Settings as `readQuiz`), `reading` whether he is speaking now.
const stateOf = ({ on, reading }) => (reading ? 'speaking' : on ? 'idle' : 'off');
// What a press does: { stop } to stop him, { read } to read what is shown, and `set` when the setting changes.
const pressed = (state) => (state === 'speaking' ? { stop: true, set: false } : state === 'off' ? { read: true, set: true } : { read: true });
const LOOK = {
  idle: { icon: 'speaker', label: 'Read aloud' },
  speaking: { icon: 'voice', label: 'Reading aloud. Stop, and do not read the next questions either' },
  off: { icon: 'mute', label: 'Read aloud is off for all questions. Turn it on and read this one' },
};

// On a page that is read only when asked for, there is nothing to turn off: a press reads it, and another one stops him.
const plainly = { state: (reading) => (reading ? 'speaking' : 'idle'), press: (state) => (state === 'speaking' ? { stop: true } : { read: true }), label: (state) => (state === 'speaking' ? 'Reading aloud. Stop' : 'Read this page aloud') };

module.exports = { LOOK, plainly, pressed, stateOf };
