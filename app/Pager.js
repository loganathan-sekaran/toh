// Pages side by side, one shown at a time, in place of one long page to scroll. Tabs at the top
// choose a page, the arrows at the bottom and a swipe to the side go to the next one, and dots show
// where you are. A page that is still too long for a small screen scrolls within itself.
import { useRef } from 'react';
import { PanResponder, Pressable, ScrollView, Text, View } from 'react-native';
import { sideways, step, swiped } from './core/pages';
import { sound } from './sounds';

// `pages` are [key, name, label]: the name is on its tab, the label is read out for it. `page` is the
// key of the one shown, `onPage` is told another. `children` draws the page shown. `words` name the two
// arrows for a screen reader, `row` lays the page out as boxes side by side, `inner` adds to its style.
export function Pager({ pages, page, onPage, c, bottom = 0, children, row = false, inner, onScroll, words = ['The group before', 'The next group'] }) {
  const tabs = useRef(null), at = Math.max(0, pages.findIndex(([key]) => key === page));
  const go = (to) => {
    const next = step(to, 0, pages.length);
    if (next === at) return;
    sound('tab'); onPage(pages[next][0]);
    if (tabs.current) tabs.current.scrollTo({ x: Math.max(0, next * 88 - 90), animated: true });
  };
  // A slider or a row that is being moved sideways keeps the touch: this only takes one that nothing else wants.
  const latest = useRef(null); latest.current = (by) => go(at + by);
  const swipe = useRef(PanResponder.create({
    onMoveShouldSetPanResponder: (e, g) => sideways(g.dx, g.dy),
    onPanResponderRelease: (e, g) => latest.current(swiped(g.dx)),
  })).current;
  const side = (by, label) => {
    const to = pages[at + by];
    return (
      <Pressable onPress={() => go(at + by)} disabled={!to} accessibilityRole="button" accessibilityLabel={label} style={{ minHeight: 44, minWidth: 96, flexShrink: 1, justifyContent: 'center', alignItems: by > 0 ? 'flex-end' : 'flex-start', opacity: to ? 1 : 0 }}>
        <Text numberOfLines={1} style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>{to ? (by > 0 ? `${to[1]} ›` : `‹ ${to[1]}`) : ''}</Text>
      </Pressable>
    );
  };
  return (
    <View style={{ flex: 1 }}>
      <View>
        <ScrollView ref={tabs} horizontal showsHorizontalScrollIndicator={false} accessibilityRole="tablist" contentContainerStyle={{ paddingHorizontal: 12, gap: 6, paddingBottom: 8 }}>
          {pages.map(([key, name, label], i) => (
            <Pressable key={key} onPress={() => go(i)} role="tab" aria-selected={key === page} accessibilityLabel={label || name}
              style={{ minHeight: 44, minWidth: 56, paddingHorizontal: 15, borderRadius: 22, alignItems: 'center', justifyContent: 'center', backgroundColor: key === page ? c.accent : c.panel }}>
              <Text style={{ color: key === page ? c.onAccent : c.ink, fontSize: 15, fontWeight: '800' }}>{name}</Text>
            </Pressable>
          ))}
        </ScrollView>
      </View>
      <View {...swipe.panHandlers} style={{ flex: 1, borderTopWidth: 1, borderColor: c.line }}>
        <ScrollView key={page} onScroll={onScroll} scrollEventThrottle={100} contentContainerStyle={{ paddingTop: 4, paddingBottom: 12, ...(row ? { flexDirection: 'row', flexWrap: 'wrap' } : {}), ...inner }}>
          {children}
        </ScrollView>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8, paddingHorizontal: 12, paddingTop: 4, paddingBottom: bottom + 6, borderTopWidth: 1, borderColor: c.line }}>
          {side(-1, words[0])}
          <View style={{ flexDirection: 'row', gap: 5 }}>{pages.map(([key]) => <View key={key} style={{ width: 7, height: 7, borderRadius: 4, backgroundColor: key === page ? c.accent : c.line }} />)}</View>
          {side(1, words[1])}
        </View>
      </View>
    </View>
  );
}
