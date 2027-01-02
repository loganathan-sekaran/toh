// The lessons that run on the shared training screen (TrainLesson.js), in the order they
// are taught. Each file holds everything about its lesson in words and numbers: ideas,
// settings, measures, design notes and quiz. `most` is how many steps a training has where that depends on the settings, and gives
// 0 where nobody can know before. Its picture is in lessons/pictures.js.
const { lengthSettings } = require('../core/length');

const TRAINED = [
  require('./line'),
  require('./boundary'),
  require('./flowers'),
  require('./tree'),
  require('./clusters'),
  require('./squeeze'),
  require('./letters'),
  require('./meanings'),
  require('./mood'),
  require('./attention'),
  require('./maze'),
  require('./chess'),
  require('./gan'),
  require('./diffusion'),
  require('./tokens'),
  require('./nextword'),
  require('./rag'),
  require('./agent'),
].map((lesson) => {
  // how long it trains and how large its batches are: the same two settings everywhere
  const more = lengthSettings(lesson.key, lesson.steps, lesson.stepName);
  return Object.assign(lesson, { settings: [...lesson.settings, ...more.settings], defaults: { ...lesson.defaults, ...more.defaults } });
});

module.exports = { TRAINED, BY_KEY: Object.fromEntries(TRAINED.map((lesson) => [lesson.key, lesson])) };
