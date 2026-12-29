// The counters at the top: days in a row, points, stars and badges, each a picture with its number.
// When one of them grows while it is on the screen, what was added flies up into it, the picture
// beats once and the number counts up to its new value. Nothing moves where calm is asked for:
// then the new number simply stands there.
import { useContext, useEffect, useRef, useState } from 'react';
import { Animated, Easing, Platform, Pressable, Text, View } from 'react-native';
import { Icon, OnScreen, useMayMove } from './Mascot';
import { countUp, gainOf, saidOf, shortOf } from './core/counters';
import { starsOf } from './core/stars';
import { useJourney } from './useJourney';
import { useStored } from './store';
import { useWay } from './useWay';
import { useSpot } from './spots';

const NATIVE = Platform.OS !== 'web', FLIGHT = 800, STEP = 60;
const PICTURE = { streak: 'streak', points: 'points', stars: 'star', badges: 'badges' };

// A picture that beats like a pulse while `on`: for the streak that is alive.
export function Beat({ on = true, children, style }) {
  const may = useMayMove(), v = useRef(new Animated.Value(0)).current, moving = on && may;
  useEffect(() => {
    if (!moving) { v.setValue(0); return undefined; }
    const loop = Animated.loop(Animated.sequence([
      Animated.timing(v, { toValue: 1, duration: 260, easing: Easing.out(Easing.quad), useNativeDriver: NATIVE }),
      Animated.timing(v, { toValue: 0, duration: 420, easing: Easing.in(Easing.quad), useNativeDriver: NATIVE }),
      Animated.delay(900),
    ]));
    loop.start();
    return () => loop.stop();
  }, [moving]);
  return <Animated.View style={[{ transform: [{ scale: v.interpolate({ inputRange: [0, 1], outputRange: [1, 1.12] }) }] }, style]}>{children}</Animated.View>;
}

function Counter({ kind, value, c, size, far, stacked }) {
  const seen = useContext(OnScreen), may = useMayMove();
  const [shown, setShown] = useState(value), [gain, setGain] = useState(0);
  const before = useRef(value), fly = useRef(new Animated.Value(1)).current, beat = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    const added = gainOf(before.current, value), from = before.current;
    before.current = value;
    if (!added || !seen || !may) { setShown(value); setGain(0); return undefined; }
    // what was added flies in from below, and the number counts up when it has arrived
    setGain(added);
    fly.setValue(0);
    const flight = Animated.timing(fly, { toValue: 1, duration: FLIGHT, easing: Easing.inOut(Easing.cubic), useNativeDriver: NATIVE });
    const bump = Animated.sequence([
      Animated.timing(beat, { toValue: 1, duration: 160, useNativeDriver: NATIVE }),
      Animated.timing(beat, { toValue: 0, duration: 260, useNativeDriver: NATIVE }),
    ]);
    const steps = countUp(from, value), timers = [];
    flight.start();
    timers.push(setTimeout(() => {
      setGain(0);
      bump.start();
      steps.forEach((n, k) => timers.push(setTimeout(() => setShown(n), k * STEP)));
    }, FLIGHT));
    return () => { flight.stop(); bump.stop(); timers.forEach(clearTimeout); setShown(value); setGain(0); };
  }, [value]);
  return (
    <View accessible accessibilityLabel={saidOf[kind](shown)} testID={`counter-${kind}`} style={{ flexDirection: stacked ? 'column' : 'row', alignItems: 'center', gap: stacked ? 0 : 5, minWidth: stacked ? undefined : size + 22 }}>
      <Animated.View style={{ transform: [{ scale: beat.interpolate({ inputRange: [0, 1], outputRange: [1, 1.45] }) }] }}>
        <Icon name={PICTURE[kind]} size={size} style={{ opacity: value ? 1 : 0.45 }} />
      </Animated.View>
      <Text style={{ color: value ? c.ink : c.soft, fontSize: size > 24 ? 17 : 15, fontWeight: '800' }}>{shortOf(shown)}</Text>
      {gain > 0 && (
        <Animated.View testID={`gain-${kind}`} pointerEvents="none" style={{ position: 'absolute', right: 0, top: 0, flexDirection: 'row', alignItems: 'center', gap: 4, borderRadius: 16, paddingHorizontal: 8, paddingVertical: 3, backgroundColor: c.pop,
          opacity: fly.interpolate({ inputRange: [0, 0.1, 0.85, 1], outputRange: [0, 1, 1, 0] }),
          transform: [{ translateY: fly.interpolate({ inputRange: [0, 1], outputRange: [far, 0] }) }, { translateX: fly.interpolate({ inputRange: [0, 1], outputRange: [-70, 0] }) }, { scale: fly.interpolate({ inputRange: [0, 0.2, 1], outputRange: [0.6, 1.5, 0.7] }) }] }}>
          <Icon name={PICTURE[kind]} size={22} />
          <Text style={{ color: c.onPop, fontSize: 16, fontWeight: '800' }}>+{gain}</Text>
        </Animated.View>
      )}
    </View>
  );
}

// `small` shows the streak and the points only, for the top of a lesson. `stacked` puts the number
// under its picture, for the narrow rail of a lesson that is shown wide. `far` is how far below
// the counter what is added starts its flight.
export function Counters({ c, small, stacked, onPress, far = 240, style, spot }) {
  const place = useSpot(spot || 'no counters');
  const { journey, streak, points } = useJourney(), [progress] = useStored('progress'), way = useWay();
  const stars = [...way.lessons, ...way.later].reduce((sum, l) => sum + starsOf(progress[way.key(l.key)]), 0), badges = Object.keys(journey.earned).length;
  const size = small ? 22 : 28, all = small ? [['streak', streak], ['points', points]] : [['streak', streak], ['points', points], ['stars', stars], ['badges', badges]];
  const row = all.map(([kind, value]) => <Counter key={kind} kind={kind} value={value} c={c} size={size} far={far} stacked={stacked} />);
  const look = [{ flexDirection: stacked ? 'column' : 'row', alignItems: 'center', justifyContent: small ? 'flex-end' : 'space-around', gap: stacked ? 6 : small ? 10 : 4, zIndex: 20 }, style];
  if (!onPress) return <View ref={place} collapsable={false} testID="counters" style={look}>{row}</View>;
  return <Pressable ref={place} testID="counters" onPress={onPress} accessibilityRole="button" accessibilityLabel={`Your counters: ${saidOf.streak(streak)}, ${saidOf.points(points)}, ${saidOf.stars(stars)}, ${saidOf.badges(badges)}`} style={look}>{row}</Pressable>;
}
