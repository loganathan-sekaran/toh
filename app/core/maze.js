// A maze learned by trial and error (Q-learning). For every square the learner keeps four
// guesses: how good it is to go up, right, down or left from there.
const { seededRandom } = require('./nn');

const WAYS = [[-1, 0], [0, 1], [1, 0], [0, -1]], NAMES = ['up', 'right', 'down', 'left'];
const N = 8;
// # wall, S start, G goal, P pit, . free
const MAZES = {
  rooms: { name: 'Two rooms', about: 'One gap in the wall between start and goal.', map: ['S..#....', '...#....', '...#....', '........', '...#....', '...#....', '...#...G', '...#....'] },
  winding: { name: 'Winding path', about: 'A long way round. The reward is far from the start, so the news of it takes longer to travel back.', map: ['S.......', '#######.', '........', '.#######', '........', '#######.', '........', 'G#######'] },
  pits: { name: 'Short but risky', about: 'The shortest way runs along pits. A slip there is costly.', map: ['........', '........', '........', '.######.', '........', '........', 'S......G', '.PPPPPP.'] },
  open: { name: 'Open field', about: 'No walls at all. Many ways are equally short.', map: ['S.......', '........', '........', '........', '........', '........', '........', '.......G'] },
};

class Maze {
  constructor(settings, seed = 1) {
    this.settings = settings; this.steps = 0; this.random = seededRandom(seed);
    this.map = (settings.own || MAZES[settings.maze].map).map((row) => [...row]);
    this.map.forEach((row, i) => row.forEach((what, j) => { if (what === 'S') this.start = [i, j]; if (what === 'G') this.goal = [i, j]; }));
    this.q = Array.from({ length: N * N }, () => [0, 0, 0, 0]);
    this.visits = Array(N * N).fill(0);
    this.path = [this.start]; this.lengths = []; this.shortest = this.walk();
  }

  what([i, j]) { return i < 0 || j < 0 || i >= N || j >= N ? '#' : this.map[i][j]; }
  value([i, j]) { return Math.max(...this.q[i * N + j]); }
  best([i, j]) { const q = this.q[i * N + j], top = Math.max(...q), ties = q.map((v, a) => a).filter((a) => q[a] === top); return ties[Math.floor(this.random() * ties.length)]; }

  // One move: where it leads, what it earns, and whether the attempt is over.
  go(at, way) {
    const to = [at[0] + WAYS[way][0], at[1] + WAYS[way][1]];
    if (this.what(to) === '#') return { to: at, reward: -0.01, over: false };
    if (this.what(to) === 'G') return { to, reward: 1, over: true };
    if (this.what(to) === 'P') return { to, reward: -1, over: true };
    return { to, reward: -0.01, over: false };
  }

  // One attempt, from the start until the goal, a pit, or 200 moves.
  step() {
    const { curiosity, rate, patience, slip } = this.settings;
    let at = this.start; this.path = [at]; this.how = 'lost'; this.note = null;
    for (let k = 0; k < 200; k++) {
      let way = this.random() < curiosity ? Math.floor(this.random() * 4) : this.best(at);
      const meant = way;
      if (this.random() < slip) way = Math.floor(this.random() * 4); // slippery floor
      const { to, reward, over } = this.go(at, way), here = this.q[at[0] * N + at[1]];
      const worth = reward + (over ? 0 : patience * this.value(to));
      // the move that surprised it most, to be looked at afterwards
      const before = here.slice(); here[meant] += rate * (worth - here[meant]);
      if (!this.note || Math.abs(worth - before[meant]) >= Math.abs(this.note.worth - this.note.before[this.note.way])) this.note = { at, way: meant, before, after: here[meant], worth, reward, over };
      this.visits[at[0] * N + at[1]]++;
      at = to; this.path.push(at);
      if (over) { this.how = reward > 0 ? 'goal' : 'pit'; break; }
    }
    this.lengths.push(this.how === 'goal' ? this.path.length - 1 : null);
    if (this.lengths.length > 400) this.lengths.shift();
    this.steps++;
  }

  // Following only what it has learned, without exploring or slipping. null = never arrives.
  follow() {
    let at = this.start; const path = [at], seen = new Set();
    for (let k = 0; k < 70; k++) {
      const q = this.q[at[0] * N + at[1]], key = at.join();
      if (seen.has(key) || q.every((v) => v === 0)) return { path, moves: null };
      seen.add(key);
      const { to, over, reward } = this.go(at, q.indexOf(Math.max(...q)));
      path.push(to); at = to;
      if (over) return { path, moves: reward > 0 ? path.length - 1 : null };
    }
    return { path, moves: null };
  }

  // The fewest moves there are, found by spreading out from the start.
  walk() {
    const far = { [this.start.join()]: 0 }, queue = [this.start];
    while (queue.length) {
      const at = queue.shift();
      if (this.what(at) === 'G') return far[at.join()];
      for (const [di, dj] of WAYS) { const to = [at[0] + di, at[1] + dj]; if (this.what(to) !== '#' && this.what(to) !== 'P' && far[to.join()] === undefined) { far[to.join()] = far[at.join()] + 1; queue.push(to); } }
    }
    return null;
  }

  scores() {
    const { moves } = this.follow(), recent = this.lengths.slice(-20), known = this.q.filter((q) => q.some((v) => v !== 0)).length;
    const free = this.map.flat().filter((w) => w === '.' || w === 'S').length;
    return { extra: moves === null ? 1 : Math.min(1, (moves - this.shortest) / this.shortest), arrived: recent.length ? recent.filter((n) => n !== null).length / recent.length : 0, explored: known / free };
  }
}

module.exports = { Maze, MAZES, WAYS, NAMES, N };
