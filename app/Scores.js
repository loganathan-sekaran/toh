// The Scores tab: the numbers that say how well a model is doing, each with what it means.
import { Text, View } from 'react-native';
import { diagnose, puzzleVerdict, GAP } from './core/verdicts';
import { Heading, percent, styles } from './ui';
import { scoreWords } from './core/pageWords';

const ORANGE = '#ef8a2b';

// One measure: a name, a big number, a bar, and a sentence on what it means.
export function Measure({ name, value, share, colour, c, children }) {
  return (
    <View style={{ marginTop: 14 }}>
      <View style={styles.between}>
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700', flex: 1 }}>{name}</Text>
        <Text style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>{value}</Text>
      </View>
      <View style={{ height: 10, borderRadius: 5, backgroundColor: c.panel, marginTop: 4 }}>
        <View style={{ height: 10, borderRadius: 5, backgroundColor: colour, width: `${Math.max(1, Math.min(1, share) * 100)}%` }} />
      </View>
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 4 }}>{children}</Text>
    </View>
  );
}

// Values over the course of training, one thin bar per mark.
export function Trend({ values, colour, at, c, top = Math.max(...values, 1e-6) }) {
  return (
    <View style={{ flexDirection: 'row', alignItems: 'flex-end', height: 48, gap: values.length > 100 ? 0 : 1, marginTop: 6, backgroundColor: c.panel, borderRadius: 4, overflow: 'hidden' }}>
      {values.map((v, i) => <View key={i} style={{ flex: 1, maxWidth: 10, height: Math.max(2, Math.min(1, v / top) * 48), backgroundColor: colour, opacity: i === at ? 1 : 0.5 }} />)}
    </View>
  );
}

export function Verdict({ verdict, c }) {
  const good = verdict.good === undefined ? ['Healthy', 'Finished', 'Learning', 'Just starting'].includes(verdict.name) : verdict.good;
  return (
    <View style={{ borderLeftWidth: 4, borderColor: good ? c.best : ORANGE, paddingLeft: 10, marginTop: 10 }}>
      <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{verdict.name}</Text>
      <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, marginTop: 2 }}>{verdict.text}</Text>
    </View>
  );
}

// Which digits get taken for which. Rows are the true digit, columns the answer given.
// `names` are the classes, digits unless told otherwise.
export function Confusion({ table, c, width, names }) {
  const side = names ? 84 : 22, cell = Math.floor((width - 32 - side) / table.length), called = (i) => (names ? names[i] : i);
  // right answers and mistakes are shaded on their own scales, or a few mistakes would vanish
  const mostRight = Math.max(1, ...table.map((row, digit) => row[digit]));
  const mostWrong = Math.max(1, ...table.flatMap((row, truth) => row.filter((_, answer) => answer !== truth)));
  const slips = [];
  table.forEach((row, truth) => row.forEach((count, answer) => { if (truth !== answer && count > 0) slips.push({ truth, answer, count }); }));
  slips.sort((a, b) => b.count - a.count);
  return (
    <View style={{ marginTop: 8 }}>
      <View style={{ flexDirection: 'row', marginLeft: side }}>
        {table.map((_, answer) => <Text key={answer} style={{ width: cell, textAlign: 'center', color: c.soft, fontSize: 13 }}>{called(answer)}</Text>)}
      </View>
      {table.map((row, truth) => (
        <View key={truth} style={{ flexDirection: 'row', alignItems: 'center' }}>
          <Text style={{ width: side, color: c.soft, fontSize: 13 }}>{called(truth)}</Text>
          {row.map((count, answer) => (
            <View key={answer} style={{ width: cell, height: Math.min(cell, 26), padding: 1 }}>
              <View style={{ flex: 1, borderRadius: 3, alignItems: 'center', justifyContent: 'center', backgroundColor: c.panel, overflow: 'hidden' }}>
                {count > 0 && <View style={{ position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, backgroundColor: truth === answer ? c.best : ORANGE,
                  opacity: truth === answer ? 0.35 + 0.65 * count / mostRight : 0.45 + 0.55 * count / mostWrong }} />}
                {count > 0 && truth !== answer && <Text style={{ color: c.ink, fontSize: 12, fontWeight: '800' }}>{count}</Text>}
              </View>
            </View>
          ))}
        </View>
      ))}
      <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 6 }}>
        Rows are the true {names ? 'kind' : 'digit'}, columns are its answer. Green on the diagonal is right. Orange is a mistake, with how many times.
        {slips.length === 0 ? ' No mistakes at all.' : ` Most common: ${slips.slice(0, 3).map((s) => `${names ? '' : 'a '}${called(s.truth)} read as ${called(s.answer)} (${s.count})`).join(', ')}.`}
      </Text>
    </View>
  );
}

// What the scores of the digits say: the page shows it, and it is read aloud.
function digitFacts(view) {
  const { marks, at } = view, now = marks[at], start = marks[0];
  // The verdict reads the average of the last three marks, so it does not flicker.
  const recent = marks.slice(Math.max(0, at - 2), at + 1), mean = (key) => recent.reduce((sum, m) => sum + m[key], 0) / recent.length;
  const steady = { training: mean('training'), unseen: mean('unseen'), moved: mean('moved') };
  const gap = Math.round((steady.training - steady.unseen) * 100);
  return {
    after: `${view.lookingBack ? `As it was after ${now.step} corrections.` : `After ${now.step} corrections.`} Scores are taken every few corrections, on pictures set aside for the purpose.`,
    verdict: diagnose(steady, view.settings),
    measures: [
      { name: 'Accuracy on its training pictures', value: percent(now.training), share: now.training, colour: 'accent', about: 'The share it gets right of the pictures it is learning from. This says how well it remembers.' },
      { name: 'Accuracy on unseen pictures', value: percent(now.unseen), share: now.unseen, colour: 'best',
        about: `The share it gets right of 300 pictures it has never trained on. This is the one that counts. Guessing would score 10%.${gap > GAP * 100 ? ` Lately it is ${gap} points below the training score. A gap like that means it is overfitting: learning some pictures by heart.` : ' It is close to the training score, which is what you want.'}` },
      { name: 'Accuracy when moved one pixel', value: percent(now.moved), share: now.moved, colour: null, about: 'The same unseen pictures, nudged sideways. This asks whether it copes with something a little different.' },
    ],
    loss: { name: 'Error (loss) over time', value: now.loss.toFixed(2), about: `The error measures how little belief it gave to the right answer, averaged over the unseen pictures. Zero would be perfect. It started at ${start.loss.toFixed(2)}. Training pushes the error on the training pictures down, and this one usually follows. If it climbs while training goes on, the model is overfitting.` },
  };
}
export const digitScoreWords = (view) => { const { loss, ...facts } = digitFacts(view); return scoreWords({ ...facts, measures: [...facts.measures, loss] }); };
const Measures = ({ list, c }) => list.map((m) => <Measure key={m.name} name={m.name} value={m.value} share={m.share} colour={m.colour ? c[m.colour] : ORANGE} c={c}>{m.about}</Measure>);

export function DigitScores({ view, c, width }) {
  const { marks, at } = view, now = marks[at], { after, verdict, measures, loss } = digitFacts(view);
  return (
    <View style={styles.block}>
      <Heading c={c}>How is it doing?</Heading>
      <Text style={[styles.body, { color: c.soft }]}>
        {after}
      </Text>
      <Verdict verdict={verdict} c={c} />

      <Measures list={measures} c={c} />

      <View style={{ marginTop: 16 }}>
        <View style={styles.between}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>{loss.name}</Text>
          <Text style={{ color: c.ink, fontSize: 22, fontWeight: '800' }}>{loss.value}</Text>
        </View>
        <Trend values={marks.map((m) => m.loss)} colour={c.circles} at={at} c={c} />
        <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 4 }}>
          {loss.about}
        </Text>
      </View>

      <View style={{ marginTop: 16 }}>
        <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Which digits it mixes up</Text>
        <Confusion table={now.confusion} c={c} width={width} />
      </View>
    </View>
  );
}

// For the puzzles: how the attempts have gone, and how far the model agrees with practice.
function puzzleFacts({ history, view, game }) {
  const tries = history.length, solved = history.filter((h) => h.solved).length, shortest = history.filter((h) => h.outcome === 'best').length;
  const studies = history.filter((h) => h.study && h.study.known > 0);
  const last = studies[studies.length - 1];
  const sizes = game.sizes.filter((s) => history.some((h) => h.size === s && h.mastered)).length;
  const verdict = puzzleVerdict({ history, done: !!view.done, gaveUp: !!view.gaveUp, model: view.model, sizeLabel: game.sizeLabel });
  return {
    studies, verdict, after: `After ${tries} ${tries === 1 ? 'attempt' : 'attempts'} and ${view.practised.toLocaleString()} practice moves.`,
    measures: [
      game.sizes.length > 1 && { name: 'Sizes mastered', value: `${sizes} of ${game.sizes.length}`, share: sizes / game.sizes.length, colour: 'best', about: 'A size counts as mastered when it is solved in the fewest moves and the model can find no shortcut.' },
      { name: 'Attempts solved', value: tries ? percent(solved / tries) : '0%', share: tries ? solved / tries : 0, colour: 'accent', about: 'The share of attempts that reached the goal at all. Early failures are expected: they are what it learns from.' },
      { name: 'Solved in the fewest moves', value: tries ? percent(shortest / tries) : '0%', share: tries ? shortest / tries : 0, colour: 'best', about: 'Solving is not enough. The cost of 1 per move rewards the shortest way, so this is the score that matters.' },
      last && { name: 'Agreement with practice', value: percent(last.study.rightAfter / last.study.known), share: last.study.rightAfter / last.study.known, colour: null, about: `Practice has settled the best move for ${last.study.known} positions. This is the share where the model picks that move. Before its last study it was ${percent(last.study.rightBefore / last.study.known)}.` },
    ].filter(Boolean),
  };
}
export const puzzleScoreWords = (given) => scoreWords(puzzleFacts(given));
export function PuzzleScores({ history, view, c, game }) {
  const { studies, verdict, after, measures } = puzzleFacts({ history, view, game });
  return (
    <View style={styles.block}>
      <Heading c={c}>How is it doing?</Heading>
      <Text style={[styles.body, { color: c.soft }]}>{after}</Text>
      <Verdict verdict={verdict} c={c} />
      <Measures list={measures} c={c} />
      {studies.length > 1 && (
        <View style={{ marginTop: 16 }}>
          <Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Agreement after each study</Text>
          <Trend values={studies.map((h) => h.study.rightAfter / h.study.known)} top={1} colour={ORANGE} at={studies.length - 1} c={c} />
          <Text style={{ color: c.soft, fontSize: 14, lineHeight: 20, marginTop: 4 }}>
            It can dip when a new size brings positions the model has not seen, and should climb again as it studies them.
          </Text>
        </View>
      )}
    </View>
  );
}
