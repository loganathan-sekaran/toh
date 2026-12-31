// Every scene by its sentence. A sentence that is spoken in several lessons or classes has one scene.
// An idea whose sentences do not all have a scene falls back to its simple picture.
const { sentencesOf } = require('../core/stage');

const SCENES = { ...require('./tour'), ...require('../intros').SCENES, ...require('./basics'), ...require('./networks'), ...require('./puzzles'), ...require('./numbers'), ...require('./language'), ...require('./play'), ...require('./chatbots'), ...require('./deeper'), ...require('./easy'), ...require('./school'), ...require('./courses') , ...require('./more/around'), ...require('./more/rules'), ...require('./more/prompts'), ...require('./more/numbers'), ...require('./more/phases'), ...require('./more/measure'), ...require('./more/graphs'), ...require('./more/making'), ...require('./more/seeing'), ...require('./more/talking'), ...require('./examples') };
const cache = {};
// The scenes of a text, one for each sentence, or null when one is missing.
function scenesFor(words) {
  if (cache[words] === undefined) {
    const found = sentencesOf(words).map(([from, to]) => SCENES[words.slice(from, to)]);
    cache[words] = found.every(Boolean) ? found : null;
  }
  return cache[words];
}
// Whether a lesson has scenes. Then they get the room of the training picture while Pico explains.
const illustrated = (ideas) => !!ideas && !!scenesFor(ideas[0].say);
module.exports = { SCENES, illustrated, scenesFor };
