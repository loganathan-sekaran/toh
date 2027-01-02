const { Clusters } = require('../core/clusters');
const { between, q } = require('../quiz-tools');

module.exports = {
  key: 'clusters', name: 'Finding groups', level: 1, kind: 'Learning without labels',
  about: 'Nobody says which dot belongs where. Watch k-means discover the groups by itself, and sometimes get stuck.',
  steps: 40, stepName: 'step', most: () => 0, speed: 0, freshData: true, go: 'Find the groups',
  create: (settings, seed) => new Clusters(settings, seed),
  defaults: { k: 4, start: 'random', groups: 4, spread: 'tight' },
  settings: [
    { key: 'k', name: 'How many groups to look for (k)', short: 'k', values: [1, 2, 3, 4, 5, 6, 7, 8], help: 'You choose this. The method cannot tell you, but the elbow in Scores can hint at it.' },
    { key: 'start', name: 'Where the centres start', short: 'Start', options: {
      random: { name: 'On random dots', about: 'Simple, but two centres may start in the same group and share it for good.' },
      spread: { name: 'Far apart', about: 'Each new centre starts on the dot farthest from the others. A small change that nearly always avoids getting stuck.' },
    } },
    { key: 'groups', name: 'Groups really in the data', short: 'Real groups', values: [3, 4, 5], help: 'Only possible because this data is made up. With real data nobody knows.' },
    { key: 'spread', name: 'How loose the groups are', short: 'Groups are', values: ['tight', 'loose'], help: 'Loose groups run into each other.' },
  ],
  measures: [
    { key: 'distance', name: 'Average distance to a centre', main: true, better: 'low', format: (v) => v.toFixed(2), share: (v) => Math.min(1, v), about: 'How far a dot is from its nearest centre, on average. The picture is 2 wide. Lower means tighter groups. But more centres always lower it, so compare only runs with the same number of groups.' },
  ],
  status(sim, s) {
    if (!sim.steps) return `${s.k} ${s.k === 1 ? 'centre is' : 'centres are'} dropped among the dots. No dot belongs to anything yet.`;
    if (sim.finished) {
      if (sim.matches()) return 'Settled: nothing moves any more, and it found exactly the groups the data was made from.';
      return s.k === s.groups ? 'Settled, but not on the real groups: two centres share one group, and another covers two. Try again with new luck.' : `Settled into ${s.k} ${s.k === 1 ? 'group' : 'groups'}. The data was made from ${s.groups}.`;
    }
    return sim.next === 'move' ? `Join: every dot took the colour of its nearest centre. ${sim.moved} changed.` : 'Move: every centre went to the middle of its dots.';
  },
  watch: 'Think of each dot as a shopper: how often they come goes to the right, how much they spend goes up. Nobody has labelled them. The big marks are the centres. Two steps repeat. Join: each dot takes the colour of its nearest centre. Move: each centre goes to the middle of its dots. It stops when nothing changes.',
  diagnose(now, s, sim) {
    if (!sim.finished) return { name: 'Still moving', good: true, text: 'Dots are still changing sides. Let it run until nothing changes.' };
    if (sim.matches()) return { name: 'Found them', good: true, text: 'The groups it found are the groups the data was made from. With real data you could not check this. You would look at the groups and ask whether they make sense.' };
    if (s.k === s.groups) return { name: 'Stuck', good: false, text: 'It has settled on a poor answer. Every dot is with its nearest centre and every centre is in its middle, so nothing pushes it to change. The usual cure is to start several times, or to start far apart.' };
    return s.k < s.groups ? { name: 'Too few groups', good: false, text: 'Some centres have to cover more than one real group. Look at the elbow below.' } : { name: 'Too many groups', good: false, text: 'It has cut a real group into pieces. The distance looks better, but the extra groups mean nothing.' };
  },
  ideas: [
    { term: 'Learning without labels', say: 'So far somebody always knew the right answers. Often nobody does. A shop has thousands of customers, and no list of what types there are. Finding structure without answers is called unsupervised learning, and finding groups is clustering.', picture: { kind: 'dots', dots: [[-0.6, 0.5, 6], [-0.5, 0.65, 6], [-0.7, 0.6, 6], [0.5, 0.5, 6], [0.6, 0.35, 6], [0.65, 0.6, 6], [0, -0.5, 6], [0.1, -0.65, 6], [-0.1, -0.6, 6]], note: 'dots without colours' }, see: 'Watch: the dots start out grey.' },
    { term: 'A centre for each group', say: 'Decide how many groups to look for, say three. Drop three centres, also called centroids, among the dots. Their first places are guesses, and are usually wrong.', picture: { kind: 'dots', dots: [[-0.6, 0.5, 6], [-0.5, 0.65, 6], [-0.7, 0.6, 6], [0.5, 0.5, 6], [0.6, 0.35, 6], [0.65, 0.6, 6], [0, -0.5, 6], [0.1, -0.65, 6], [-0.1, -0.6, 6]], movers: [[[-0.6, 0.9], [-0.6, 0.58], 0], [[0.1, 0.3], [0.58, 0.48], 1], [[0.3, 0], [0, -0.58], 2]], note: 'centres travel to their groups' }, see: 'Watch: the big marks are the centres.' },
    { term: 'Join, then move', say: 'Two steps repeat. First every dot joins the nearest centre. Then every centre moves to the middle of the dots that joined it. For dots at two, four and nine, the middle is five. After a few rounds nothing changes, and it stops. This is called k-means.', picture: { kind: 'flow', boxes: ['join', 'move', 'join', 'move', 'settled'], note: 'two steps, repeated' }, see: 'Watch: use One step to see each half.' },
    { term: 'Getting stuck', say: 'Sometimes two centres start in the same group and share it, while another centre must cover two groups. Nothing pushes them apart. The answer is settled, but poor. So people run it many times and keep the best.', picture: { kind: 'bars', labels: ['random start', 'start far apart'], from: [0, 0], to: [0.58, 1], note: 'how often it finds four groups' }, see: 'Design: Same, new luck, a few times.' },
    { term: 'How many groups', say: 'More centres always bring the dots closer to one. With a centre on every dot the distance is zero, and you have learned nothing. Say the average distance is ten with two centres, four with three, and three and a half with four. After three, more centres hardly help. This point is called the elbow.', picture: { kind: 'bars', labels: ['two', 'three', 'four', 'five', 'six'], from: [0.55, 0.55, 0.55, 0.55, 0.55], to: [0.55, 0.33, 0.12, 0.116, 0.11], note: 'distance for each number of groups' }, see: 'Scores: the elbow chart.' },
    { term: 'What the groups mean', say: 'The method finds groups, not reasons. It is for a person to look at a group and say, these are the weekend shoppers. Sometimes a group means nothing at all, and that is an answer too.', picture: { kind: 'cards', count: 9, note: 'a person gives the group a name' }, see: 'Watch: decide what you would call each group of shoppers.' },
  ],
  notes: [
    { question: 'How should the centres start?', text: ['The plainest way is to start on random dots. Over 200 runs with four tight groups, that found the real groups only 58% of the time. Starting far apart found them every time.', 'Share of 200 runs that found the real groups:'],
      bar: 'share of runs that found the groups', rows: [['Random, 3 groups', '84%', 0.845, false], ['Random, 4 groups', '58%', 0.585, false], ['Random, 5 groups', '39%', 0.395, false], ['Far apart, 4 groups', '100%', 1, false], ['Far apart, 5 groups', '100%', 1, false]],
      decision: 'In real work, start far apart, or start many times and keep the best. This lesson starts at random on purpose, so that you see it get stuck.', tryIt: [['Start far apart', { start: 'spread' }], ['5 groups, random start', { k: 5, groups: 5 }]] },
    { question: 'How do you choose the number of groups?', text: ['The average distance always falls as centres are added, so the lowest distance is not the best answer. Look for where it stops falling fast. With four tight groups, middle of 10 runs:'],
      bar: 'average distance to a centre', rows: [['2 centres', '0.55', 0.547, false], ['3 centres', '0.33', 0.332, false], ['4 centres', '0.12', 0.124, true], ['5 centres', '0.12', 0.116, false], ['6 centres', '0.11', 0.11, false]],
      decision: 'Four. Going from 3 to 4 cuts the distance to about a third. Going from 4 to 5 changes almost nothing. That bend is the elbow.', tryIt: [['Try 3 centres', { k: 3, start: 'spread' }], ['Try 6 centres', { k: 6, start: 'spread' }]] },
    { question: 'Why not use a neural network?', text: ['A network learns from right answers, and there are none here. K-means needs only distances, has no learning rate, settles in a handful of steps, and its result, a few centres, is easy to explain.', 'Its weakness is that it only finds round groups of similar size.'],
      decision: 'Use the simple method when it fits. Try it on data of your own before reaching for something bigger.' },
  ],
  quiz: [
    q('Learning without labels', 'What makes this unsupervised learning?', 'No example comes with a right answer', 'The method only sees where the dots are.', ['Nobody watches it while it is training', 'The word is about missing answers, not about watching.'], ['It uses no data', 'It needs data. What it lacks is labels.'], ['It has only one group', 'It can find many groups. The point is that no answers are given.']),
    q('Join, then move', 'In the Join step, which centre does a dot join?', 'The one nearest to it', 'Distance is all that counts.', ['The one with the fewest dots', 'Group sizes play no part.'], ['The one it joined last time', 'It joins afresh each time, so it can change sides.'], ['The one with the most dots', 'Size does not count. Only the distance does.']),
    q('Join, then move', 'When does k-means stop?', 'When no dot changes its group any more', 'Then the centres would not move either, so nothing can change.', ['When every group has the same size', 'Groups may end up with very different sizes.'], ['When the distance reaches zero', 'That would need a centre on every dot.'], ['After exactly ten rounds', 'There is no fixed number. It stops when nothing changes.']),
    q('Getting stuck', 'It settled with two centres sharing one real group. What helps?', 'Start again from other places', 'From a different start it may well find the better answer.', ['Let it run for longer', 'It has settled. More steps change nothing.'], ['Lower the learning rate', 'K-means has no learning rate.'], ['Use fewer dots', 'Fewer dots do not free the centres. A new start can.']),
    (r) => { const e = between(r, 3, 5); const at = (k) => (k < e ? 0.15 + 0.2 * (e - k) : 0.15 - 0.01 * (k - e)).toFixed(2); return q('How many groups', `The distance is ${at(e - 1)} with ${e - 1} centres, ${at(e)} with ${e}, and ${at(e + 1)} with ${e + 1}. Which number would you choose?`, String(e), `Up to ${e} the distance falls fast. After that it hardly changes. That bend is the elbow.`, [String(e + 1), 'It has the lowest distance, but only just. More centres always lower it a little.'], [String(e - 1), `One more centre still makes a big difference, so ${e - 1} is too few.`], ['The highest number possible', 'More centres always lower the distance a little. Choose where the gain stops.']); },
    q('How many groups', 'Why not simply choose the number of groups with the lowest distance?', 'More centres always lower the distance, down to zero with one on every dot', 'The lowest distance would be a useless answer: every dot its own group.', ['The distance cannot be measured', 'It can, and it is shown in Scores.'], ['A lower distance is worse', 'Lower is better when the number of groups is the same.'], ['Fewer centres always give a lower distance, so the lowest one would mean a single group', 'It is the other way round. More centres lower it.']),
    q('What the groups mean', 'K-means returns three groups of customers. Who decides what they mean?', 'A person who looks at what the members have in common', 'The method knows distances. It does not know what a weekend shopper is.', ['The method names them', 'It only numbers them.'], ['The largest group is always the most important', 'Size says nothing about meaning.'], ['The computer that ran it', 'A computer gives numbers. A person has to say what they mean.']),
  ],
};
