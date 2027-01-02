// A small reinforcement learner. It knows nothing about Tower of Hanoi.
//
// To try another kind of network, pass `createNetwork`. It must return an object with
// ranked(position), learn(batch, rate) and shakeUp(random). read(position) is optional and
// only used to show the notes on screen.
//
// It is told: every move costs 1, a refused move changes nothing, and the game
// ends when the puzzle is solved. It is not told the rules or the solution.
//
// Two parts learn side by side:
//
// Notebook (Q-learning): for every position and move it has tried, "how many more
//   moves until I finish if I do this?". Exact with practice, but it needs a page
//   for every position, and positions triple with each disc.
//
// Network: reads a position one disc at a time, largest first. It holds one short
//   "note", swaps it for another after each disc, and the last note decides the
//   move. It learns to agree with the notebook. With only 16 notes it cannot
//   memorise positions, so it has to find a rule, and a rule works at any size.

function seededRandom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const best = (list, from = 0, to = list.length) => {
  let b = from;
  for (let i = from + 1; i < to; i++) if (list[i] > list[b]) b = i;
  return b - from;
};

// Two moves can be equally good. Either one counts as the best.
const isBest = (wanted, move) => wanted[move] >= Math.max(...wanted) - 1e-9;

// ---------------------------------------------------------------- network
class Network {
  constructor(symbols, moves, random, notes = 16) {
    Object.assign(this, { S: symbols, A: moves, K: notes });
    const gauss = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    // change[symbol][old note][new note], starting with a mild habit of keeping the note
    this.change = Float64Array.from({ length: symbols * notes * notes },
      (_, i) => 0.3 * gauss() + (Math.floor(i / notes) % notes === i % notes ? 2 : 0));
    this.answer = Float64Array.from({ length: notes * moves }, () => 0.3 * gauss());
    this.adam = [this.change, this.answer].map((w) => ({ m: new Float64Array(w.length), v: new Float64Array(w.length) }));
    this.steps = 0;
    this.sharpen();
  }

  // Turn raw weights into probabilities, and into the plain rule used for playing.
  sharpen() {
    const { S, A, K, change } = this;
    this.P = this.P || new Float64Array(change.length);
    this.nextNote = this.nextNote || new Uint8Array(S * K);
    for (let r = 0; r < S * K; r++) {
      let top = -Infinity, sum = 0;
      for (let j = 0; j < K; j++) top = Math.max(top, change[r * K + j]);
      for (let j = 0; j < K; j++) sum += this.P[r * K + j] = Math.exp(change[r * K + j] - top);
      for (let j = 0; j < K; j++) this.P[r * K + j] /= sum;
      this.nextNote[r] = best(change, r * K, r * K + K);
    }
  }

  // The note after each disc. notes[0] is always 0, the blank note.
  read(position) {
    const notes = [0];
    for (const s of position) notes.push(this.nextNote[s * this.K + notes[notes.length - 1]]);
    return notes;
  }

  // For showing on screen. While playing it holds exactly one note, but underneath each
  // note has a strength. `notes[i]` is how strongly it leans to each note after disc i,
  // and `moves` is how strongly the final note favours each move.
  blend(position) {
    const { K, A, P } = this, notes = [];
    let h = new Float32Array(K);
    h[0] = 1;
    for (const s of position) {
      const next = new Float32Array(K);
      for (let i = 0; i < K; i++) if (h[i] > 1e-6) for (let j = 0; j < K; j++) next[j] += h[i] * P[(s * K + i) * K + j];
      notes.push(h = next);
    }
    return { notes, moves: this.favoured(this.read(position).pop()) };
  }

  favoured(note, into = new Float32Array(this.A), at = 0) {
    const { A, answer } = this;
    let top = -Infinity, sum = 0;
    for (let a = 0; a < A; a++) top = Math.max(top, answer[note * A + a]);
    for (let a = 0; a < A; a++) sum += into[at + a] = Math.exp(answer[note * A + a] - top);
    for (let a = 0; a < A; a++) into[at + a] /= sum;
    return into;
  }

  // For showing backpropagation on one example: the error at the moves, traced back
  // through the notes disc by disc. Changes nothing. `notes[i][n]` is how much note n
  // after disc i is to blame (0 to 1), `moves[a]` is how far move a is from what was wanted.
  blame(position, wanted) {
    const { K, A, P } = this, T = position.length, h = [new Float64Array(K)];
    h[0][0] = 1;
    for (let t = 0; t < T; t++) {
      const next = new Float64Array(K), base = position[t] * K * K;
      for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) next[j] += h[t][i] * P[base + i * K + j];
      h.push(next);
    }
    const score = new Float64Array(A);
    for (let i = 0; i < K; i++) for (let a = 0; a < A; a++) score[a] += h[T][i] * this.answer[i * A + a];
    const top = Math.max(...score), e = score.map((x) => Math.exp(x - top)), sum = e.reduce((x, y) => x + y);
    const moves = Float32Array.from(e, (x, a) => x / sum - wanted[a]);
    let back = new Float64Array(K);
    for (let i = 0; i < K; i++) for (let a = 0; a < A; a++) back[i] += moves[a] * this.answer[i * A + a];
    const notes = Array(T);
    let most = 1e-12;
    for (let t = T - 1; t >= 0; t--) {
      notes[t] = Float32Array.from(back, (b, i) => Math.abs(b * h[t + 1][i]));
      most = Math.max(most, ...notes[t]);
      const prev = new Float64Array(K), base = position[t] * K * K;
      for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) prev[i] += P[base + i * K + j] * back[j];
      back = prev;
    }
    notes.forEach((n) => n.forEach((v, i) => { n[i] = v / most; }));
    return { notes, moves };
  }

  // A copy of everything it knows right now, as probabilities, for before/after pictures.
  snapshot() {
    const answer = new Float32Array(this.K * this.A);
    for (let n = 0; n < this.K; n++) this.favoured(n, answer, n * this.A);
    return { change: Float32Array.from(this.P), answer };
  }

  // Moves from favourite to least favourite.
  ranked(position) {
    const n = this.read(position).pop();
    const score = this.answer.subarray(n * this.A, (n + 1) * this.A);
    return Array.from(score.keys()).sort((a, b) => score[b] - score[a]);
  }

  // One small improvement towards the wanted move probabilities.
  learn(batch, rate) {
    const { S, A, K, P } = this;
    const gP = new Float64Array(P.length), gA = new Float64Array(this.answer.length);
    let loss = 0;
    for (const { position, wanted } of batch) {
      const T = position.length, h = [new Float64Array(K)];
      h[0][0] = 1;
      for (let t = 0; t < T; t++) {
        const next = new Float64Array(K), base = position[t] * K * K;
        for (let i = 0; i < K; i++) {
          const p = h[t][i];
          if (p > 1e-9) for (let j = 0; j < K; j++) next[j] += p * P[base + i * K + j];
        }
        h.push(next);
      }
      const score = new Float64Array(A);
      for (let i = 0; i < K; i++) for (let a = 0; a < A; a++) score[a] += h[T][i] * this.answer[i * A + a];
      const top = Math.max(...score), e = score.map((x) => Math.exp(x - top)), sum = e.reduce((x, y) => x + y);
      let back = new Float64Array(K);
      for (let a = 0; a < A; a++) {
        const p = e[a] / sum, d = (p - wanted[a]) / batch.length;
        loss -= wanted[a] * Math.log(p + 1e-12) / batch.length;
        for (let i = 0; i < K; i++) {
          gA[i * A + a] += d * h[T][i];
          back[i] += d * this.answer[i * A + a];
        }
      }
      for (let t = T - 1; t >= 0; t--) {
        const prev = new Float64Array(K), base = position[t] * K * K;
        for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
          gP[base + i * K + j] += h[t][i] * back[j];
          prev[i] += P[base + i * K + j] * back[j];
        }
        back = prev;
      }
    }
    // from probabilities back to raw weights
    const gC = new Float64Array(P.length);
    for (let r = 0; r < S * K; r++) {
      let mean = 0;
      for (let j = 0; j < K; j++) mean += P[r * K + j] * gP[r * K + j];
      for (let j = 0; j < K; j++) gC[r * K + j] = P[r * K + j] * (gP[r * K + j] - mean);
    }
    this.steps++;
    const c1 = 1 - 0.9 ** this.steps, c2 = 1 - 0.999 ** this.steps;
    [[this.change, gC], [this.answer, gA]].forEach(([w, g], k) => {
      const { m, v } = this.adam[k];
      for (let i = 0; i < w.length; i++) {
        m[i] = 0.9 * m[i] + 0.1 * g[i];
        v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
        w[i] -= rate * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-7);
      }
    });
    this.sharpen();
    return loss;
  }

  // Stuck for a long time: loosen the habits so it can settle into better ones.
  // The notebooks are kept, so no experience is lost.
  shakeUp(random, keep = 0.3, noise = 0.5) {
    for (const w of [this.change, this.answer]) {
      for (let i = 0; i < w.length; i++) {
        w[i] = keep * w[i] + noise * Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
      }
    }
    this.adam.forEach(({ m, v }) => { m.fill(0); v.fill(0); });
    this.steps = 0;
    this.sharpen();
  }
}

// ---------------------------------------------------------------- notebook
class Notebook {
  constructor(puzzle) {
    this.puzzle = puzzle;
    this.pages = new Map(); // one page per position seen
  }

  page(position) {
    const key = position.join("");
    let p = this.pages.get(key);
    if (!p) {
      const A = this.puzzle.moves.length;
      // Untried moves are rated 0 ("maybe I finish at once"), which makes them tempting.
      p = { position, value: new Float64Array(A), leadsTo: Array(A), solved: this.puzzle.isSolved(position), proven: -Infinity };
      if (p.solved) p.proven = 0;
      this.pages.set(key, p);
    }
    return p;
  }

  write(page, move, landed) {
    page.leadsTo[move] = this.page(landed);
    this.update(page, move);
  }

  // Q-learning: this move cost 1, plus the best known way to finish from where it led.
  update(page, move) {
    const to = page.leadsTo[move];
    const value = -1 + (to.solved ? 0 : Math.max(...to.value));
    const changed = Math.abs(value - page.value[move]);
    page.value[move] = value;
    // The best way out that has really been played, with no untried moves in it.
    if (!page.solved && to.proven - 1 > page.proven) { page.proven = to.proven - 1; return 1; }
    return changed;
  }

  // Experience replay: go over remembered moves again so news travels back quickly.
  replay(rounds) {
    for (let r = 0; r < rounds; r++) {
      let changed = 0;
      for (const p of this.pages.values()) p.leadsTo.forEach((to, m) => { if (to) changed += this.update(p, m); });
      if (!changed) return;
    }
  }

  // Positions worth teaching: those where hope and proof agree, so no untried move
  // could still turn out better. What is taught comes from proof only: a move counts
  // for as much as the best finish that has really been played through it.
  lessons(sharpness = 4) {
    const out = [];
    for (const p of this.pages.values()) {
      if (p.solved || Math.max(...p.value) !== p.proven) continue;
      const e = p.leadsTo.map((to) => (to ? Math.exp(sharpness * (to.proven - 1 - p.proven)) : 0));
      const sum = e.reduce((a, b) => a + b);
      out.push({ position: p.position, wanted: e.map((x) => x / sum) });
    }
    return out;
  }
}

// ---------------------------------------------------------------- learner
class Learner {
  constructor(puzzle, { seed = 1, practiceMoves = 120, studySteps = 40, rate = 0.01, curiosity = 0.1, notes = 16, batch = 64, drillUpTo = 4, patience = 15,
    createNetwork = (p, random) => new Network(p.symbols, p.moves.length, random, notes) } = {}) {
    Object.assign(this, { puzzle, practiceMoves, studySteps, rate, curiosity, batch, drillUpTo, patience });
    this.random = seededRandom(seed);
    this.network = createNetwork(puzzle, this.random);
    this.failures = {};
    this.books = {}; // one notebook per size
    this.totalMoves = 0;
  }

  // The network plays alone from the start. If the rules refuse its favourite move it
  // tries the next one. Coming back to an earlier position means it is going in circles,
  // and since it always answers the same way it would never get out: attempt over.
  attempt(size, position = this.puzzle.start(size)) {
    const seen = new Set([position.join("")]), events = [];
    let refused = 0, moves = 0;
    while (!this.puzzle.isSolved(position)) {
      let next = null;
      const notes = this.network.read && this.network.read(position);
      for (const move of this.network.ranked(position)) {
        next = this.puzzle.play(position, move);
        events.push({ move, position, next, notes });
        if (next) break;
        refused++;
      }
      moves++;
      position = next;
      const key = position.join("");
      if (seen.has(key)) return { size, events, moves, refused, solved: false };
      seen.add(key);
    }
    return { size, events, moves, refused, solved: true };
  }

  // Trial and error from scrambled positions, writing every result in the notebook.
  practice(size, count = this.practiceMoves) {
    const { puzzle, random } = this, events = [];
    const book = (this.books[size] = this.books[size] || new Notebook(puzzle));
    let position = null;
    for (let i = 0; i < count; i++) {
      while (!position || puzzle.isSolved(position)) position = puzzle.scramble(size, random);
      const page = book.page(position);
      const move = random() < this.curiosity ? Math.floor(random() * puzzle.moves.length) : this.mostPromising(page);
      const next = puzzle.play(position, move);
      const was = page.leadsTo[move] ? page.value[move] : null; // null = never tried before
      book.write(page, move, next || position);
      // For display: the notebook's ratings for this position, right after this try.
      events.push({ move, position, next, was, ratings: Float32Array.from(page.value),
        tried: page.leadsTo.map((to) => !!to), finished: !!next && puzzle.isSolved(next) });
      position = next || position;
      this.totalMoves++;
    }
    book.replay(50);
    return events;
  }

  mostPromising(page) {
    const top = Math.max(...page.value), ties = [];
    page.value.forEach((v, m) => { if (v === top) ties.push(m); });
    return ties[Math.floor(this.random() * ties.length)];
  }

  // The network studies the notebooks, giving every size equal attention.
  study(steps = this.studySteps) {
    const shelves = Object.values(this.books).map((b) => b.lessons()).filter((l) => l.length);
    if (!shelves.length) return null;
    let loss = 0;
    for (let s = 0; s < steps; s++) {
      const batch = Array.from({ length: this.batch }, (_, i) => {
        const shelf = shelves[i % shelves.length];
        return shelf[Math.floor(this.random() * shelf.length)];
      });
      loss = this.network.learn(batch, this.rate);
    }
    return loss;
  }

  // Share of the notebook's positions where the network picks the notebook's best move.
  agreement(size) {
    const lessons = this.books[size] ? this.books[size].lessons() : [];
    if (!lessons.length) return 0;
    return lessons.filter((l) => isBest(l.wanted, this.network.ranked(l.position)[0])).length / lessons.length;
  }

  // How many moves the network needs from here, or Infinity if it slips up on the way.
  movesNeeded(position) {
    const result = this.attempt(position.length, position);
    return result.solved && !result.refused ? result.moves : Infinity;
  }

  // Self-check, with no outside help: at points along its own route, and from some scrambled
  // positions, would one different move and then carrying on have been quicker?
  foundShortcut({ size, events }, samples = 150) {
    const positions = [];
    for (let i = 0; i < samples; i++) {
      positions.push(this.puzzle.scramble(size, this.random));
      positions.push(events[Math.floor(this.random() * events.length)].position);
    }
    return positions.some((position) => {
      if (this.puzzle.isSolved(position)) return false;
      const usual = this.movesNeeded(position);
      if (usual === Infinity) return true;
      return this.puzzle.moves.some((_, move) => {
        const next = this.puzzle.play(position, move);
        return next && 1 + this.movesNeeded(next) < usual;
      });
    });
  }

  // Ready for a bigger puzzle? It must be solved cleanly and pass the self-check. Small
  // sizes (up to `drillUpTo`) must also be practised until the network agrees with the
  // notebook everywhere. The true minimum is never consulted.
  mastered(result) {
    const { size } = result;
    if (!result.solved || result.refused) return false;
    if (size <= this.drillUpTo && this.agreement(size) < 1) return false;
    return !this.foundShortcut(result);
  }

  // One iteration: play alone, and if that was not good enough, practise and study.
  round(size) {
    const result = this.explain(this.attempt(size));
    result.mastered = this.mastered(result);
    if (result.mastered) return result;
    this.failures[size] = (this.failures[size] || 0) + 1;
    result.practice = this.practice(size);
    result.shaken = this.failures[size] % this.patience === 0;
    // A model can answer false: it has nothing to shake.
    if (result.shaken && this.network.shakeUp(this.random) === false) result.shaken = false;
    if (result.shaken) {
      if (this.network.snapshot) result.before = this.network.snapshot(); // so the picture shows the study alone
    }
    result.study = this.studyReport(size, () => this.study());
    if (this.network.snapshot) result.after = this.network.snapshot();
    return result;
  }

  // Runs the study session and records, for display, how the network compared with the
  // notebook before and after, with one position it got wrong as a worked example.
  studyReport(size, study) {
    const { network } = this;
    const lessons = Object.values(this.books).flatMap((b) => b.lessons());
    const picks = () => lessons.map((l) => network.ranked(l.position)[0]);
    const right = (p) => p.filter((m, i) => isBest(lessons[i].wanted, m)).length;
    const before = picks();
    const wrong = lessons.map((l, i) => i).filter((i) => !isBest(lessons[i].wanted, before[i]));
    const pick = wrong.filter((i) => lessons[i].position.length === size);
    const at = (pick.length ? pick : wrong)[0];
    let example = null;
    if (at !== undefined) {
      const { position, wanted } = lessons[at];
      example = { position, wanted: best(wanted), move: before[at] };
      if (network.blend) { // extras for drawing the inside of this kind of network
        Object.assign(example, { notes: network.read(position), glow: network.blend(position), blame: network.blame(position, wanted) });
      }
    }
    const met = Object.values(this.books).reduce((n, b) => n + b.pages.size, 0);
    study();
    const after = picks();
    if (example) Object.assign(example, { moveAfter: after[at], fixed: isBest(lessons[at].wanted, after[at]) });
    return { met, known: lessons.length, rightBefore: right(before), rightAfter: right(after), example };
  }

  // Adds what the network was "thinking" at each move, for display only.
  explain(result) {
    const { network } = this;
    if (!network.blend) return result;
    result.before = network.snapshot();
    let last = null;
    for (const e of result.events) {
      e.glow = last && last.position === e.position ? last.glow : network.blend(e.position);
      last = e;
    }
    return result;
  }
}

module.exports = { Learner, Network, Notebook, seededRandom, best };
