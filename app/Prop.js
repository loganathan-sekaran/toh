// The props: things from the lessons and rewards that move by themselves. Modelled and
// rendered in Blender by scripts/make_pictures.py, like Professor Pico.
import { Image } from 'react-native';
import { Film } from './Mascot';

const FILMS = {
  // one for each lesson, and the Lab
  networks: require('./assets/props/networks.png'), line: require('./assets/props/line.png'), boundary: require('./assets/props/boundary.png'), flowers: require('./assets/props/flowers.png'),
  clusters: require('./assets/props/clusters.png'), digits: require('./assets/props/digits.png'), squeeze: require('./assets/props/squeeze.png'), letters: require('./assets/props/letters.png'),
  meanings: require('./assets/props/meanings.png'), mood: require('./assets/props/mood.png'), attention: require('./assets/props/attention.png'), maze: require('./assets/props/maze.png'),
  river: require('./assets/props/river.png'), hanoi: require('./assets/props/hanoi.png'), gan: require('./assets/props/gan.png'), diffusion: require('./assets/props/diffusion.png'), tree: require('./assets/props/tree.png'), tokens: require('./assets/props/tokens.png'),
  nextword: require('./assets/props/nextword.png'), rag: require('./assets/props/rag.png'), agent: require('./assets/props/agent.png'), lab: require('./assets/props/lab.png'), chess: require('./assets/props/chess.png'),
  // rewards and reminders
  chest: require('./assets/props/chest.png'), trophy: require('./assets/props/trophy.png'), rocket: require('./assets/props/rocket.png'), mix: require('./assets/props/mix.png'),
  bell: require('./assets/props/bell.png'), medal: require('./assets/props/medal.png'),
};
// The first picture of each film, for lessons that are out of sight. A whole film takes about
// 4 MB of memory while it is shown, so the home screen keeps only the ones you can see.
const STILLS = {
  networks: require('./assets/stills/networks.png'), line: require('./assets/stills/line.png'), boundary: require('./assets/stills/boundary.png'), flowers: require('./assets/stills/flowers.png'),
  clusters: require('./assets/stills/clusters.png'), digits: require('./assets/stills/digits.png'), squeeze: require('./assets/stills/squeeze.png'), letters: require('./assets/stills/letters.png'),
  meanings: require('./assets/stills/meanings.png'), mood: require('./assets/stills/mood.png'), attention: require('./assets/stills/attention.png'), maze: require('./assets/stills/maze.png'),
  river: require('./assets/stills/river.png'), hanoi: require('./assets/stills/hanoi.png'), gan: require('./assets/stills/gan.png'), diffusion: require('./assets/stills/diffusion.png'), tree: require('./assets/stills/tree.png'), tokens: require('./assets/stills/tokens.png'),
  nextword: require('./assets/stills/nextword.png'), rag: require('./assets/stills/rag.png'), agent: require('./assets/stills/agent.png'), lab: require('./assets/stills/lab.png'), chess: require('./assets/stills/chess.png'),
};
const PACE = { bell: 55, networks: 90, attention: 120, digits: 110 };

export const hasProp = (name) => !!FILMS[name];
export const Prop = ({ name, size, rounds = 3, still, style }) => (still && STILLS[name]
  ? <Image source={STILLS[name]} style={[{ width: size, height: size }, style]} fadeDuration={0} accessible={false} aria-hidden accessibilityIgnoresInvertColors />
  : <Film source={FILMS[name]} size={size} pace={PACE[name] || 95} rounds={rounds} style={style} />);
