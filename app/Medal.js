// A badge: the medal rendered by scripts/make_pictures.py, pale until it is earned. The six for stars and
// challenges are those medals in other colours.
import { Image, View } from 'react-native';

const MEDALS = {
  first: require('./assets/badges/first.png'), perfect: require('./assets/badges/perfect.png'),
  streak3: require('./assets/badges/streak3.png'), streak7: require('./assets/badges/streak7.png'), streak30: require('./assets/badges/streak30.png'),
  level0: require('./assets/badges/level0.png'), level1: require('./assets/badges/level1.png'), level2: require('./assets/badges/level2.png'), level3: require('./assets/badges/level3.png'),
  level4: require('./assets/badges/level4.png'), level5: require('./assets/badges/level5.png'), level6: require('./assets/badges/level6.png'), level7: require('./assets/badges/level7.png'),
  maker: require('./assets/badges/maker.png'), reader: require('./assets/badges/reader.png'), all: require('./assets/badges/all.png'),
  stars3: require('./assets/badges/stars3.png'), strict: require('./assets/badges/strict.png'), challenge1: require('./assets/badges/challenge1.png'), challenge5: require('./assets/badges/challenge5.png'),
  lab1: require('./assets/badges/lab1.png'), lab5: require('./assets/badges/lab5.png'), labSharp: require('./assets/badges/labSharp.png'), labAll: require('./assets/badges/labAll.png'), labLeap: require('./assets/badges/labLeap.png'), labMaster: require('./assets/badges/labMaster.png'),
  once1: require('./assets/badges/once1.png'), once5: require('./assets/badges/once5.png'), once15: require('./assets/badges/once15.png'), once30: require('./assets/badges/once30.png'),
  row3: require('./assets/badges/row3.png'), row5: require('./assets/badges/row5.png'), row10: require('./assets/badges/row10.png'),
  challengeDays: require('./assets/badges/challengeDays.png'), challengeAll: require('./assets/badges/challengeAll.png'),
};
export const Medal = ({ id, size, earned = true }) => (
  <View accessible={false} aria-hidden style={{ width: size, height: size, opacity: earned ? 1 : 0.22 }}>
    <Image source={MEDALS[id]} style={{ width: size, height: size }} resizeMode="contain" accessibilityIgnoresInvertColors />
  </View>
);
