// Professor Pico, the tutor. Every pose is a short film of 24 pictures made by scripts/make_professor.py,
// and has one meaning throughout the app:
//   point   shows the way: the home screen, the start of something, "look here"
//   wave    says hello: the first idea of a lesson
//   read    explains: the ideas, telling a story
//   close   goes into detail, with an open hand (he stays where he is: coming nearer was scary)
//   look    follows a small chart: while a model trains
//   think   is thinking: a question is waiting for an answer, a result needs another look
//   idea    has a bright idea: a right answer, the key thought
//   oops    something went wrong: a wrong answer, a model that failed
//   build   is at work: the Lab, the settings of a model
//   note    writes it down: something saved, something to come back to
//   cap     celebrates: a quiz passed, a model that works
import { createContext, useContext, useEffect, useState } from 'react';
import { AccessibilityInfo, AppState, Image, View } from 'react-native';
import { useStored } from './store';

const FILMS = {
  point: require('./assets/mascot/point.png'),
  wave: require('./assets/mascot/wave.png'),
  read: require('./assets/mascot/read.png'),
  close: require('./assets/mascot/close.png'),
  look: require('./assets/mascot/look.png'),
  think: require('./assets/mascot/think.png'),
  idea: require('./assets/mascot/idea.png'),
  oops: require('./assets/mascot/oops.png'),
  build: require('./assets/mascot/build.png'),
  cap: require('./assets/mascot/cap.png'),
  note: require('./assets/mascot/note.png'),
};
// The picture to rest on, and whether he goes on for as long as he is shown. The others play
// three times and then stand still, so that nothing fidgets beside a text you are reading.
const REST = { idea: 12, wave: 6, oops: 6, note: 12 }, GOES_ON = ['look'];
const ACROSS = 6, DOWN = 4, FRAMES = ACROSS * DOWN;
// Milliseconds for each picture. Calm things move calmly.
const PACE = { read: 120, close: 90, look: 110, think: 80, note: 120 }, USUAL = 65;

// False inside anything that is hidden, so that nothing plays where nobody can see it.
export const OnScreen = createContext(true);

// Asked once before the first screen is drawn, so that the opening already knows.
let deviceCalm = false;
export const askCalm = () => AccessibilityInfo.isReduceMotionEnabled().then((v) => { deviceCalm = !!v; }).catch(() => {});

// Whether pictures may move: not if the device or the Settings screen asks for calm.
export function useMayMove() {
  const [{ calm }] = useStored('settings'), [device, setDevice] = useState(deviceCalm), [front, setFront] = useState(true);
  useEffect(() => {
    let here = true;
    AccessibilityInfo.isReduceMotionEnabled().then((v) => { if (here) setDevice(!!v); }).catch(() => {});
    const a = AccessibilityInfo.addEventListener('reduceMotionChanged', (v) => setDevice(!!v)), b = AppState.addEventListener('change', (s) => setFront(s === 'active'));
    return () => { here = false; if (a) a.remove(); b.remove(); };
  }, []);
  return !calm && !device && front;
}

// Plays a sheet of pictures, `rounds` times over, and comes to rest where it began.
// Decoration only, so screen readers pass over it.
export function Film({ source, size, first = 0, pace = USUAL, rounds = 3, style }) {
  const seen = useContext(OnScreen), may = useMayMove(), [frame, setFrame] = useState(first);
  useEffect(() => {
    setFrame(first);
    if (!seen || !may || rounds === 0) return undefined;
    let k = 0;
    const timer = setInterval(() => {
      k++;
      if (k >= FRAMES * rounds) clearInterval(timer);
      setFrame((first + k) % FRAMES);
    }, pace);
    return () => clearInterval(timer);
  }, [source, seen, may, rounds]);
  return (
    <View accessible={false} aria-hidden pointerEvents="none" style={[{ width: size, height: size, overflow: 'hidden' }, style]}>
      <Image source={source} accessibilityIgnoresInvertColors fadeDuration={0} resizeMode="stretch"
        style={{ position: 'absolute', width: size * ACROSS, height: size * DOWN, left: -size * (frame % ACROSS), top: -size * Math.floor(frame / ACROSS) }} />
    </View>
  );
}

export const Mascot = ({ pose = 'point', size = 96, style }) => (
  <Film source={FILMS[pose]} size={size} first={REST[pose] || 0} pace={PACE[pose]} rounds={GOES_ON.includes(pose) ? Infinity : 3} style={style} />
);

// Small pictures for tabs and buttons, from scripts/make_pictures.py.
const ICONS = {
  ideas: require('./assets/icons/ideas.png'),
  watch: require('./assets/icons/watch.png'),
  inside: require('./assets/icons/inside.png'),
  scores: require('./assets/icons/scores.png'),
  test: require('./assets/icons/test.png'),
  lab: require('./assets/icons/test.png'), // the Lab tab of a lesson and its results
  attempts: require('./assets/icons/tries.png'),
  quiz: require('./assets/icons/quiz.png'),
  design: require('./assets/icons/design.png'),
  settings: require('./assets/icons/settings.png'),
  streak: require('./assets/icons/streak.png'),
  points: require('./assets/icons/points.png'),
  // for the Settings screen: its groups and what is set in them
  you: require('./assets/icons/you.png'), profiles: require('./assets/icons/profiles.png'), goals: require('./assets/icons/goals.png'), look: require('./assets/icons/look.png'), colours: require('./assets/icons/colours.png'), captions: require('./assets/icons/captions.png'), speaker: require('./assets/icons/speaker.png'), voice: require('./assets/icons/voice.png'), mute: require('./assets/icons/mute.png'), sounds: require('./assets/icons/sounds.png'), backup: require('./assets/icons/backup.png'), cloud: require('./assets/icons/cloud.png'), motion: require('./assets/icons/motion.png'), turn: require('./assets/icons/turn.png'), screen: require('./assets/icons/screen.png'), name: require('./assets/icons/name.png'),
  bookmark: require('./assets/icons/bookmark.png'),
  badges: require('./assets/icons/badges.png'),
  reminder: require('./assets/icons/reminder.png'),
  target: require('./assets/icons/target.png'), lock: require('./assets/icons/lock.png'), star: require('./assets/icons/star.png'), starOff: require('./assets/icons/star_off.png'), glow: require('./assets/icons/glow.png'), challenge: require('./assets/icons/challenge.png'),
  ...Object.fromEntries([require('./assets/icons/emblem0.png'), require('./assets/icons/emblem1.png'), require('./assets/icons/emblem2.png'), require('./assets/icons/emblem3.png'), require('./assets/icons/emblem4.png'), require('./assets/icons/emblem5.png'), require('./assets/icons/emblem6.png'), require('./assets/icons/emblem7.png')].map((picture, level) => [`emblem${level}`, picture])), // one for each level of the way
};
export const Icon = ({ name, size, style }) => (
  <Image source={ICONS[name]} style={[{ width: size, height: size }, style]} resizeMode="contain" accessible={false} aria-hidden accessibilityIgnoresInvertColors />
);
