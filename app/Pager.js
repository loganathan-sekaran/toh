// Pages side by side, one shown at a time, in place of one long page to scroll. Tabs at the top
// choose a page (they wrap onto a second line when there are many, so that none is hidden), the arrows at the bottom and a swipe to the side go to the next one, and dots show
// where you are. A page that is still too long for a small screen scrolls within itself.
import { useEffect, useRef } from 'react';
import { PanResponder, Pressable, ScrollView, Text, View } from 'react-native';
import { Icon } from './Mascot';
import { sideways, step, swiped } from './core/pages';
import { Shift, useShift } from './Motion';
import { between } from './core/transitions';

// `pages` are [key, name, label, icon]: the name is on its tab, the label is read out for it, and the icon, if there is one, stands before the name. `page` is the
// key of the one shown, `onPage` is told another. `children` draws the page shown. `words` name the two
// arrows for a screen reader, `row` lays the page out as boxes side by side, `inner` adds to its style,
// `offset` is how far down the page is shown at first, and `pinned` is drawn above the page and does
// not scroll with it.
export function Pager({ pages, page, onPage, c, bottom = 0, children, row = false, inner, onScroll, offset = 0, pinned = null, words = ['The group before', 'The next group'], tabsRef, bodyRef, control }) {
  // the page opens `offset` down: where the browser does not take that from the list itself, it is moved there
  const body = useRef(null), down = useRef(offset);
  // `control` lets the tour move the page: so many points further down, or back to its top
  if (control) control.current = { by: (dy) => { if (body.current && body.current.scrollTo) { down.current = Math.max(0, down.current + dy); body.current.scrollTo({ y: down.current, animated: false }); } }, top: () => { down.current = 0; if (body.current && body.current.scrollTo) body.current.scrollTo({ y: 0, animated: false }); } };
  useEffect(() => { const wait = setTimeout(() => { if (offset > 0 && body.current && body.current.scrollTo) body.current.scrollTo({ y: offset, animated: false }); }, 60); return () => clearTimeout(wait); }, [page]);
  const at = Math.max(0, pages.findIndex(([key]) => key === page));
  const [shift, move] = useShift();
  const go = (to) => {
    const next = step(to, 0, pages.length);
    if (next === at) return;
    move(between(at, next)); onPage(pages[next][0]);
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
        <View ref={tabsRef} collapsable={false} accessibilityRole="tablist" style={{ flexDirection: 'row', flexWrap: 'wrap', paddingHorizontal: 12, gap: 6, paddingBottom: 8 }}>
          {pages.map(([key, name, label, icon], i) => (
            <Pressable key={key} onPress={() => go(i)} role="tab" aria-selected={key === page} accessibilityLabel={label || name}
              style={{ minHeight: 40, minWidth: 48, paddingHorizontal: 13, paddingLeft: icon ? 9 : 13, borderRadius: 22, flexDirection: 'row', gap: 6, alignItems: 'center', justifyContent: 'center', backgroundColor: key === page ? c.accent : c.panel }}>
              {!!icon && <Icon name={icon} size={22} />}
              <Text style={{ color: key === page ? c.onAccent : c.ink, fontSize: 15, fontWeight: '800' }}>{name}</Text>
            </Pressable>
          ))}
        </View>
      </View>
      <View {...swipe.panHandlers} style={{ flex: 1, borderTopWidth: 1, borderColor: c.line }}>
        {pinned}
        <View ref={bodyRef} collapsable={false} style={{ flex: 1 }}>
        <Shift shift={shift}>
        <ScrollView key={page} ref={body} contentOffset={{ x: 0, y: offset }} onScroll={(e) => { down.current = e.nativeEvent.contentOffset.y; if (onScroll) onScroll(e); }} scrollEventThrottle={100} contentContainerStyle={{ paddingTop: 4, paddingBottom: 12, ...(row ? { flexDirection: 'row', flexWrap: 'wrap' } : {}), ...inner }}>
          {children}
        </ScrollView>
        </Shift>
        </View>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8, paddingHorizontal: 12, paddingTop: 4, paddingBottom: bottom + 6, borderTopWidth: 1, borderColor: c.line }}>
          {side(-1, words[0])}
          <View style={{ flexDirection: 'row', gap: 5 }}>{pages.map(([key]) => <View key={key} style={{ width: 7, height: 7, borderRadius: 4, backgroundColor: key === page ? c.accent : c.line }} />)}</View>
          {side(1, words[1])}
        </View>
      </View>
    </View>
  );
}
