// Muting everything for a while, with one press: Professor Pico's voice, the music and the sounds.
// What was set before is remembered in `muted`, and comes back with the next press. The words of a
// lesson are shown while it is muted, since nothing reads them.

// Whether everything is quiet because it was muted. Someone who turned the voice or the sounds back on
// by hand in Settings has ended the mute that way.
const isMuted = (s) => !!s.muted && !s.sound && s.effects === 'off';

// What to change in the settings to mute, or to bring back what was there before.
const mute = (s) => (isMuted(s) ? {} : { muted: { sound: !!s.sound, effects: s.effects, captions: !!s.captions }, sound: false, effects: 'off', captions: true });
const unmute = (s) => (isMuted(s) ? { muted: null, sound: s.muted.sound, effects: s.muted.effects, captions: s.muted.captions } : s.muted ? { muted: null } : {});
const toggled = (s) => (isMuted(s) ? unmute(s) : mute(s));

// Whether he says hello aloud when the app opens. He does not, unless that was asked for in Settings.
const greets = (s) => !!s.sound && s.greet === true;

module.exports = { greets, isMuted, mute, toggled, unmute };
