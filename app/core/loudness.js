// How loud a sound is: by the setting, by what kind it is, and softer while Professor Pico
// speaks, so that his words are never covered.
const LEVELS = { off: 0, soft: 0.35, full: 0.85 };
const SMALL = ['pick', 'next', 'open', 'back', 'dive', 'slide', 'turn', 'retry', 'rise']; // heard all the time, so kept in the background
const loudness = (setting, name, speaking) => (LEVELS[setting] === undefined ? LEVELS.soft : LEVELS[setting]) * (SMALL.includes(name) ? 0.7 : 1) * (speaking ? 0.35 : 1);

module.exports = { LEVELS, SMALL, loudness };
