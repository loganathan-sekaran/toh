// The step-by-step reasoning behind an example, as a list that opens one step at a time.
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { Button, Heading, styles } from './ui';
import { ReadPage } from './ReadAloud';
import { noteWords } from './core/pageWords';

export function DesignNotes({ notes, c, onTry, subject }) {
  const [open, setOpen] = useState(0);
  return (
    <View style={styles.block}>
      <ReadPage c={c} when={[open]} style={{ paddingHorizontal: 0, paddingTop: 0 }} text={() => noteWords(notes, open)}><Heading c={c}>Why it is built this way</Heading></ReadPage>
      <Text style={[styles.body, { color: c.soft }]}>
        The questions that came up while designing {subject}, what was tried, what was measured, and what was decided. Tap a step to open it.
      </Text>
      {notes.map((step, i) => {
        const isOpen = open === i;
        return (
          <View key={i} style={{ borderTopWidth: 1, borderColor: c.line, marginTop: 10, paddingTop: 4 }}>
            <Pressable onPress={() => setOpen(isOpen ? -1 : i)} accessibilityRole="button" aria-expanded={isOpen}
              style={{ flexDirection: 'row', alignItems: 'center', minHeight: 48, gap: 10 }}>
              <View style={{ width: 30, height: 30, borderRadius: 15, backgroundColor: isOpen ? c.accent : c.panel, alignItems: 'center', justifyContent: 'center' }}>
                <Text style={{ color: isOpen ? c.onAccent : c.ink, fontSize: 15, fontWeight: '800' }}>{i + 1}</Text>
              </View>
              <Text style={{ flex: 1, color: c.ink, fontSize: 17, lineHeight: 22, fontWeight: '700' }}>{step.question}</Text>
              <Text style={{ color: c.soft, fontSize: 22 }}>{isOpen ? '−' : '+'}</Text>
            </Pressable>
            {isOpen && (
              <View style={{ paddingBottom: 8 }}>
                {step.text.map((paragraph, k) => (
                  <Text key={k} style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 8 }}>{paragraph}</Text>
                ))}
                {step.rows && (
                  <View style={{ marginTop: 10, gap: 8 }}>
                    <Text style={{ color: c.soft, fontSize: 14 }}>Bars show the {step.bar}. A full red bar means it did not finish.</Text>
                    {step.rows.map(([setting, outcome, share, chosen]) => (
                      <View key={setting} style={{ borderRadius: 8, padding: 8, backgroundColor: chosen ? c.panel : 'transparent', borderWidth: chosen ? 2 : 0, borderColor: c.accent }}>
                        <Text style={{ color: c.ink, fontSize: 15, lineHeight: 20 }}>
                          <Text style={{ fontWeight: '800' }}>{setting}{chosen ? ' (chosen)' : ''}: </Text>{outcome}
                        </Text>
                        {share === 'failed' && <View style={{ height: 8, borderRadius: 4, backgroundColor: c.circles, marginTop: 5 }} />}
                        {typeof share === 'number' && (
                          <View style={{ height: 8, borderRadius: 4, backgroundColor: c.line, marginTop: 5 }}>
                            <View style={{ height: 8, borderRadius: 4, backgroundColor: chosen ? c.best : c.accent, width: `${Math.max(1, share * 100)}%` }} />
                          </View>
                        )}
                      </View>
                    ))}
                  </View>
                )}
                <View style={{ borderLeftWidth: 4, borderColor: c.best, paddingLeft: 10, marginTop: 12 }}>
                  <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23 }}><Text style={{ fontWeight: '800' }}>Decision. </Text>{step.decision}</Text>
                </View>
                {step.tryIt && (
                  <View style={[styles.buttons, { flexWrap: 'wrap' }]}>
                    {step.tryIt.map(([label, settings]) => <Button key={label} c={c} title={label} onPress={() => onTry(settings)} />)}
                  </View>
                )}
                {step.tryIt && <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>Each button starts a new run with that one setting changed, so you can watch the effect.</Text>}
              </View>
            )}
          </View>
        );
      })}
    </View>
  );
}
