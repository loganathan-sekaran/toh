// A chess board with the pieces from Blender (scripts/make_pictures.py).
import { Image, Pressable, View } from 'react-native';
import { nameOf } from './core/chess';

const PICTURES = {
  1: require('./assets/chess/pawn_white.png'), 2: require('./assets/chess/knight_white.png'), 3: require('./assets/chess/bishop_white.png'), 4: require('./assets/chess/rook_white.png'), 5: require('./assets/chess/queen_white.png'), 6: require('./assets/chess/king_white.png'),
  9: require('./assets/chess/pawn_black.png'), 10: require('./assets/chess/knight_black.png'), 11: require('./assets/chess/bishop_black.png'), 12: require('./assets/chess/rook_black.png'), 13: require('./assets/chess/queen_black.png'), 14: require('./assets/chess/king_black.png'),
};
export const PIECE_NAMES = { 1: 'pawn', 2: 'knight', 3: 'bishop', 4: 'rook', 5: 'queen', 6: 'king' };
export const Piece = ({ piece, size }) => <Image source={PICTURES[piece]} style={{ width: size, height: size }} fadeDuration={0} accessible={false} accessibilityIgnoresInvertColors />;

// `last` is the move just played, `picked` the square of the chosen piece, `targets` where it can
// go. With `onPress` every square is a button.
export function ChessBoard({ board, size, last, picked, targets = [], check, flipped, onPress, label }) {
  const cell = Math.floor(size / 8), from = last ? last & 127 : -1, to = last ? (last >> 7) & 127 : -1, order = [0, 1, 2, 3, 4, 5, 6, 7];
  if (flipped) order.reverse();
  return (
    <View accessible={!onPress} accessibilityRole={onPress ? undefined : 'image'} accessibilityLabel={onPress ? undefined : label} style={{ width: cell * 8 + 8, alignSelf: 'center', borderWidth: 4, borderRadius: 8, borderColor: '#24356b', overflow: 'hidden' }}>
      {order.map((y) => (
        <View key={y} style={{ flexDirection: 'row' }}>
          {order.map((x) => {
            const sq = 16 * y + x, p = board[sq], light = (x + y) % 2 === 0, moved = sq === from || sq === to, target = targets.includes(sq);
            const style = { width: cell, height: cell, alignItems: 'center', justifyContent: 'center', backgroundColor: sq === picked ? '#ffc93c' : sq === check ? '#ff8a80' : moved ? (light ? '#ffe9a8' : '#e2b93f') : light ? '#d9efec' : '#57a8a1' };
            const inside = (
              <>
                {!!p && <Piece piece={p} size={cell * 0.94} />}
                {target && <View style={{ position: 'absolute', width: cell * (p ? 0.92 : 0.32), height: cell * (p ? 0.92 : 0.32), borderRadius: cell, backgroundColor: p ? 'transparent' : '#5b3fd6', borderWidth: p ? 3 : 0, borderColor: '#5b3fd6' }} />}
              </>
            );
            return onPress
              ? <Pressable key={x} onPress={() => onPress(sq)} accessibilityRole="button" accessibilityLabel={`${nameOf(sq)}${p ? `, ${p & 8 ? 'black' : 'white'} ${PIECE_NAMES[p & 7]}` : ''}${target ? ', you can go here' : ''}`} style={style}>{inside}</Pressable>
              : <View key={x} style={style}>{inside}</View>;
          })}
        </View>
      ))}
    </View>
  );
}
