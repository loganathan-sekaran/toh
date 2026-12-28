// Steps to put in order. Each one is dragged to its place, and the whole order is checked at once (see
// core/handsOn.js). The place numbers stand still on the left: there the page can be scrolled.
import { useEffect, useRef, useState } from 'react';
import { Animated, PanResponder, Platform, Text, View } from 'react-native';
import { moved, orderScore } from './core/handsOn';
import { offered } from './core/labs';
import { Button } from './ui';

const GAP = 8, LEAST = 54;

// One step. `place` is where it lies now, `held` how far it has been dragged from there, or null.
function Step({ name, place, count, tall, held, onGrab, onDrag, onDrop, onMove, onTall, c }) {
  const top = useRef(new Animated.Value(place * (tall + GAP))).current, on = held !== null;
  const latest = useRef(null);
  latest.current = { onGrab, onDrag, onDrop };
  useEffect(() => {
    const to = place * (tall + GAP);
    if (on) { top.setValue(to + held); return undefined; }
    const slide = Animated.timing(top, { toValue: to, duration: 140, useNativeDriver: false });
    slide.start();
    return () => slide.stop();
  }, [place, tall, held]);
  const touch = useRef(PanResponder.create({
    onStartShouldSetPanResponder: () => true, onMoveShouldSetPanResponder: () => true, onPanResponderTerminationRequest: () => false,
    onPanResponderGrant: () => latest.current.onGrab(),
    onPanResponderMove: (e, g) => latest.current.onDrag(g.dy),
    onPanResponderRelease: (e, g) => latest.current.onDrop(g.dy), onPanResponderTerminate: () => latest.current.onDrop(0),
  })).current;
  // without dragging: a screen reader offers the two moves, and in a browser the arrow keys make them
  const web = Platform.OS === 'web' ? { tabIndex: 0, onKeyDown: (e) => { const by = { ArrowUp: -1, ArrowDown: 1 }[e.key]; if (by) { e.preventDefault(); onMove(by); } } } : {};
  return (
    <Animated.View {...touch.panHandlers} {...web} accessible accessibilityRole="button" accessibilityLabel={`Place ${place + 1} of ${count}: ${name}`} accessibilityHint="Drag it to its place"
      accessibilityActions={[{ name: 'up', label: 'Move up' }, { name: 'down', label: 'Move down' }]} onAccessibilityAction={(e) => onMove(e.nativeEvent.actionName === 'up' ? -1 : 1)}
      style={{ position: 'absolute', left: 0, right: 0, top, height: tall, zIndex: on ? 2 : 1, elevation: on ? 6 : 0, borderRadius: 14, borderWidth: 2, borderColor: on ? c.accent : c.line, backgroundColor: c.panel, justifyContent: 'center', ...(Platform.OS === 'web' ? { touchAction: 'none', userSelect: 'none', cursor: on ? 'grabbing' : 'grab' } : {}) }}>
      <View pointerEvents="none" onLayout={(e) => onTall(e.nativeEvent.layout.height)} style={{ flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 12, paddingVertical: 6 }}>
        <Text style={{ flex: 1, color: c.ink, fontSize: 15, lineHeight: 20, fontWeight: '700' }}>{name}</Text>
        {/* a grip: three lines, as on lists that can be put in order */}
        <View style={{ gap: 4 }}>{[0, 1, 2].map((k) => <View key={k} style={{ width: 18, height: 2.5, borderRadius: 2, backgroundColor: on ? c.accent : c.soft }} />)}</View>
      </View>
    </Animated.View>
  );
}

export const firstOrder = (lab) => ({ order: offered(lab, 1) });

export function OrderLab({ lab, c, onDone, work }) {
  const { order } = work.now, count = order.length;
  const [tall, setTall] = useState(LEAST), [drag, setDrag] = useState(null); // drag: { item, from, dy }
  const pitch = tall + GAP, placeFor = ({ from, dy }) => Math.max(0, Math.min(count - 1, from + Math.round(dy / pitch)));
  // while a step is dragged the others make room for it, and only letting go changes the order
  const shown = drag ? moved(order, drag.from, placeFor(drag)) : order;
  const put = (from, to) => { if (to >= 0 && to < count && to !== from) work.put({ order: moved(order, from, to) }); };
  const finish = () => {
    const score = orderScore(lab, order);
    onDone({ right: score.right, of: score.of }, score.notes, score.right === score.of ? null : `${score.right} of the ${score.of} steps follow each other in the right order.`);
  };
  return (
    <View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 8 }}>Hold a step and drag it up or down to its place.</Text>
      <View style={{ flexDirection: 'row', gap: 8, marginTop: 8 }}>
        <View pointerEvents="none" style={{ width: 24 }}>
          {order.map((_, k) => <View key={k} style={{ height: tall, marginBottom: GAP, justifyContent: 'center' }}><Text style={{ color: c.accent, fontSize: 17, fontWeight: '800', textAlign: 'center' }}>{k + 1}</Text></View>)}
        </View>
        <View style={{ flex: 1, height: count * pitch }}>
          {lab.steps.map((name, item) => {
            const from = order.indexOf(item), mine = !!drag && drag.item === item;
            return (
              <Step key={item} name={name} count={count} tall={tall} c={c} place={mine ? drag.from : shown.indexOf(item)} held={mine ? drag.dy : null}
                onGrab={() => setDrag({ item, from, dy: 0 })} onDrag={(dy) => setDrag({ item, from, dy })}
                onDrop={(dy) => { put(from, placeFor({ from, dy })); setDrag(null); }}
                onMove={(by) => put(from, from + by)} onTall={(h) => setTall((old) => Math.max(old, Math.ceil(h) + 4))} />
            );
          })}
        </View>
      </View>
      <View style={{ marginTop: 6 }}><Button c={c} main title="Check my order" onPress={finish} /></View>
    </View>
  );
}
