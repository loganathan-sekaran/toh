// The stars of a finished quiz, drawn: three places in a row, the middle one a little larger and
// higher. A star that was won has a light behind it. How strong that light is says how well it
// went (see shineOf in core/stars.js): three stars shine and their light breathes, two shine less,
// and a single star is dull. A place that was not won is pale.
import { useEffect, useRef } from 'react';
import { Animated, View } from 'react-native';
import { Icon, useMayMove } from './Mascot';
import { shineOf, starsText } from './core/stars';

export function Stars({ count, size = 64 }) {
  const shine = shineOf(count), may = useMayMove(), moving = shine.moves && may;
  const breath = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    if (!moving) { breath.setValue(0); return undefined; }
    const loop = Animated.loop(Animated.sequence([
      Animated.timing(breath, { toValue: 1, duration: 1100, useNativeDriver: true }),
      Animated.timing(breath, { toValue: 0, duration: 1100, useNativeDriver: true }),
    ]));
    loop.start();
    return () => loop.stop();
  }, [moving]);
  return (
    <View accessible accessibilityRole="image" accessibilityLabel={starsText(count)} testID="stars" style={{ flexDirection: 'row', justifyContent: 'center', alignItems: 'flex-end', gap: 6, height: size * 1.5, marginBottom: 4 }}>
      {[1, 2, 3].map((n) => {
        const won = n <= count, side = n === 2 ? size * 1.2 : size, light = side * shine.wide;
        return (
          <View key={n} testID={won ? 'star-won' : 'star-open'} style={{ width: side, height: side, alignItems: 'center', justifyContent: 'center', marginBottom: n === 2 ? size * 0.22 : 0 }}>
            {won && shine.glow > 0 && (
              <Animated.View testID="star-glow" pointerEvents="none" style={{ position: 'absolute', width: light, height: light, opacity: moving ? breath.interpolate({ inputRange: [0, 1], outputRange: [shine.glow * 0.7, shine.glow] }) : shine.glow, transform: [{ scale: moving ? breath.interpolate({ inputRange: [0, 1], outputRange: [0.92, 1.08] }) : 1 }] }}>
                <Icon name="glow" size={light} />
              </Animated.View>
            )}
            <Icon name={won ? 'star' : 'starOff'} size={side} style={{ opacity: won ? shine.dull : 0.4 }} />
          </View>
        );
      })}
    </View>
  );
}
