import { useEffect, useState } from 'react';
import { Text, View } from 'react-native';
import { useKept } from '../useKept';
import { Button, Field, Heading, styles } from '../ui';

function Note({ note, c, top }) {
  return (
    <View style={{ borderRadius: 8, overflow: 'hidden', backgroundColor: c.page, borderLeftWidth: 4, borderColor: top ? c.best : c.line, padding: 8, marginTop: 6 }}>
      <View style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${note.alike * 100}%`, backgroundColor: c.best, opacity: 0.18 }} />
      <Text style={{ color: c.ink, fontSize: 14, lineHeight: 19 }}>{note.text} <Text style={{ color: c.soft }}>({Math.round(note.alike * 100)}% alike)</Text></Text>
    </View>
  );
}

export function Stage({ sim, size, c }) {
  const now = sim.now;
  return (
    <View style={{ minHeight: size, borderRadius: 10, backgroundColor: c.panel, padding: 12, justifyContent: 'center' }}>
      {!now ? <Text style={{ color: c.soft, fontSize: 16, textAlign: 'center' }}>12 notes, 12 questions. Press "Ask 12 questions".</Text> : (
        <>
          <Text style={{ color: c.ink, fontSize: 18, fontWeight: '800' }}>{now.question}</Text>
          {now.found.slice(0, 2).map((n, i) => <Note key={n.i} note={n} c={c} top={i === 0} />)}
          <View style={{ flexDirection: 'row', gap: 8, marginTop: 8 }}>
            {[['From memory', now.memory, false], ['With notes', now.answer === null ? 'I do not know.' : now.answer, now.right]].map(([head, text, right]) => (
              <View key={head} style={{ flex: 1 }}>
                <Text style={{ color: right ? c.best : c.circles, fontSize: 13, fontWeight: '800' }}>{head} {right ? '✓' : '✕'}</Text>
                <Text numberOfLines={4} style={{ color: c.ink, fontSize: 14, lineHeight: 18 }}>{text}</Text>
              </View>
            ))}
          </View>
        </>
      )}
    </View>
  );
}

export function Test({ sim, c, show }) {
  const [note, setNote] = useState(''), [ask, setAsk] = useKept('rag.ask', 'Can children swim on Sunday?'), [own, setOwn] = useKept('rag.notes', []);
  // The learner's own notes go into the library again when the lesson is opened another time. Starting
  // again clears them out, as it always did (see `clears` in rag.js).
  useEffect(() => { const fresh = own.filter((text) => !sim.notes.includes(text)); fresh.forEach((text) => sim.add(text)); if (fresh.length) show(); }, []);
  const r = ask.trim() ? sim.ask(ask) : null;
  const add = () => { if (note.trim().length < 4) return; sim.add(note.trim()); setOwn((list) => [...list, note.trim()].slice(-20)); setNote(''); show(); };
  return (
    <View style={styles.block}>
      <Heading c={c}>Your own question</Heading>
      <Field c={c} label="Your question" value={ask} onChange={setAsk} />
      {r && r.found.map((n, i) => <Note key={n.i} note={n} c={{ ...c, page: c.panel }} top={i === 0} />)}
      {r && <Text style={{ color: c.ink, fontSize: 16, lineHeight: 23, marginTop: 8 }}><Text style={{ fontWeight: '800' }}>Answer: </Text>{r.answer === null ? 'I do not know.' : r.answer}</Text>}
      <View style={{ marginTop: 20 }}><Heading c={c}>Add a note</Heading></View>
      <Text style={[styles.body, { color: c.soft }]}>Write a fact it cannot know, such as "My cat is called Pixel". Then ask about it above. It is known at once, without any training.</Text>
      <Field c={c} label="Your note" value={note} onChange={setNote} placeholder="A new fact" onSubmit={add} />
      <View style={styles.buttons}><Button c={c} main title="Add to the library" disabled={note.trim().length < 4} onPress={add} /></View>
      <Text style={{ color: c.soft, fontSize: 14, marginTop: 8 }}>{sim.notes.length} notes in the library. New ones stay until you start again.</Text>
    </View>
  );
}
