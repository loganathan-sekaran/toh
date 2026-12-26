// The tutor itself, in the poses rendered by scripts/make_mascots.py.
import { Image } from 'react-native';

const POSES = {
  tutor: require('./assets/mascot/tutor.png'),
  graduate: require('./assets/mascot/graduate.png'),
  idea: require('./assets/mascot/idea.png'),
  book: require('./assets/mascot/book.png'),
};

// Decoration only, so screen readers pass over it.
export const Mascot = ({ pose = 'tutor', size = 96, style }) => (
  <Image source={POSES[pose]} style={[{ width: size, height: size }, style]} resizeMode="contain" accessible={false} aria-hidden accessibilityIgnoresInvertColors />
);
