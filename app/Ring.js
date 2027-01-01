// The ring around a lesson: a part for the lesson, one for its training, one for its quiz and one for its labs, each lit as
// far as it is done (see core/ring.js). When all of it is done, the ring glows.
import { View } from 'react-native';
import { Icon } from './Mascot';
import { complete, marksOf, ringText } from './core/ring';

export const RING = 9; // how far the ring stands out around what it surrounds
// The colour of each part, lit. They are the same in the legend.
export const ringColours = (c) => ({ lesson: c.accent, train: c.best, quiz: c.pop, labs: c.bar });

// `size` is the size of what the ring goes round. The ring itself is drawn `RING` further out, in a
// box of `size + 2 * RING` that it fills.
export function Ring({ parts, size, c, dim = false }) {
  const colours = ringColours(c), all = complete(parts), box = size + 2 * RING, radius = size / 2 + RING / 2 + 1, marks = marksOf(parts);
  const long = Math.max(4, (2 * Math.PI * radius * ((360 / parts.length - 14) / 360)) / 8 - 2.5);
  return (
    <View testID="ring" accessible accessibilityRole="image" accessibilityLabel={ringText(parts)} pointerEvents="none" style={{ position: 'absolute', left: 0, top: 0, width: box, height: box, opacity: dim ? 0.45 : 1 }}>
      {all && <View testID="ring-glow" style={{ position: 'absolute', left: -box * 0.2, top: -box * 0.2, opacity: 0.75 }}><Icon name="glow" size={box * 1.4} /></View>}
      {marks.map((mark, k) => {
        const a = (mark.angle * Math.PI) / 180;
        return <View key={k} testID={mark.lit ? `ring-${mark.part}-lit` : undefined} style={{ position: 'absolute', left: box / 2 + radius * Math.sin(a) - long / 2, top: box / 2 - radius * Math.cos(a) - 4, width: long, height: 8, borderRadius: 4, backgroundColor: mark.lit ? colours[mark.part] : c.line, transform: [{ rotate: `${mark.angle}deg` }] }} />;
      })}
    </View>
  );
}
