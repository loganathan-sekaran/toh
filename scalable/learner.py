"""A small reinforcement learner. It knows nothing about Tower of Hanoi.

It is told: every move costs 1, a refused move changes nothing, and the game ends
when the puzzle is solved. It is not told the rules or the solution.

Two parts learn side by side:

Notebook (Q-learning): for every position and move it has tried, "how many more
  moves until I finish if I do this?". Exact with practice, but it needs a row for
  every position, and positions triple with each disc.

Network: reads a position one disc at a time, largest first. It holds one short
  "note", swaps it for another after each disc, and the last note decides the
  move. It learns to agree with the notebook. With only 16 notes it cannot
  memorise positions, so it has to find a rule, and a rule works at any size.
"""
import numpy as np


class Network:
    def __init__(self, symbols, moves, rng, notes=16):
        self.S, self.A, self.K = symbols, moves, notes
        # change[symbol, old note, new note], starting with a mild habit of keeping the note
        self.change = 0.3 * rng.normal(size=(symbols, notes, notes)) + 2 * np.eye(notes)
        self.answer = 0.3 * rng.normal(size=(notes, moves))
        self._reset_adam()
        self.sharpen()

    def _reset_adam(self):
        self.adam = [[np.zeros_like(w), np.zeros_like(w)] for w in (self.change, self.answer)]
        self.steps = 0

    def sharpen(self):
        """Turn raw weights into probabilities, and into the plain rule used for playing."""
        e = np.exp(self.change - self.change.max(-1, keepdims=True))
        self.P = e / e.sum(-1, keepdims=True)
        self.next_note = self.change.argmax(-1)  # next_note[symbol, note]

    def read(self, position):
        """The note after each disc. notes[0] is always 0, the blank note."""
        notes = [0]
        for symbol in position:
            notes.append(int(self.next_note[symbol, notes[-1]]))
        return notes

    def ranked(self, position):
        """Moves from favourite to least favourite."""
        return [int(m) for m in np.argsort(-self.answer[self.read(position)[-1]], kind="stable")]

    def learn(self, batch, rate):
        """One small improvement towards the wanted move probabilities."""
        B, T = len(batch), max(len(position) for position, _ in batch)
        pos, keep = np.zeros((B, T), dtype=int), np.zeros((B, T, 1))
        for b, (position, _) in enumerate(batch):  # shorter puzzles are padded and skipped
            pos[b, T - len(position):] = position
            keep[b, T - len(position):] = 1
        wanted = np.array([w for _, w in batch])

        # forward: while learning, the note is a blend (a probability for each note)
        h = [np.eye(self.K)[np.zeros(B, dtype=int)]]
        for t in range(T):
            new = np.einsum("bi,bij->bj", h[t], self.P[pos[:, t]])
            h.append(keep[:, t] * new + (1 - keep[:, t]) * h[t])
        score = h[T] @ self.answer
        p = np.exp(score - score.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        loss = -(wanted * np.log(p + 1e-12)).sum() / B

        # backward
        d = (p - wanted) / B
        g_answer, back = h[T].T @ d, d @ self.answer.T
        g_P = np.zeros_like(self.P)
        for t in reversed(range(T)):
            k = keep[:, t]
            np.add.at(g_P, pos[:, t], (k * h[t])[:, :, None] * back[:, None, :])
            back = k * np.einsum("bij,bj->bi", self.P[pos[:, t]], back) + (1 - k) * back
        g_change = self.P * (g_P - (self.P * g_P).sum(-1, keepdims=True))

        self.steps += 1  # Adam
        for w, g, (m, v) in zip((self.change, self.answer), (g_change, g_answer), self.adam):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            w -= rate * (m / (1 - 0.9 ** self.steps)) / (np.sqrt(v / (1 - 0.999 ** self.steps)) + 1e-7)
        self.sharpen()
        return loss

    def shake_up(self, rng, keep=0.3, noise=0.5):
        """Stuck for a long time: loosen the habits so it can settle into better ones."""
        for w in (self.change, self.answer):
            w *= keep
            w += noise * rng.normal(size=w.shape)
        self._reset_adam()
        self.sharpen()


class Notebook:
    """One row per position of one size."""

    def __init__(self, puzzle, size):
        self.puzzle, self.size = puzzle, size
        n, A = puzzle.symbols ** size, len(puzzle.moves)
        self.positions = [None] * n
        # Untried moves are rated 0 ("maybe I finish at once"), which makes them tempting.
        self.value = np.zeros((n, A))
        self.leads_to = np.full((n, A), -1)       # row reached by each tried move
        self.solved = np.zeros(n, dtype=bool)
        # The best way out that has really been played, with no untried moves in it.
        self.proven = np.full(n, -np.inf)

    def row(self, position):
        i = 0
        for symbol in position:
            i = i * self.puzzle.symbols + symbol
        if self.positions[i] is None:
            self.positions[i] = position
            if self.puzzle.is_solved(position):
                self.solved[i], self.proven[i] = True, 0
        return i

    def write(self, row, move, landed):
        """Q-learning: this move cost 1, plus the best known way to finish from where it led."""
        to = self.row(landed)
        self.leads_to[row, move] = to
        self.value[row, move] = -1 + (0 if self.solved[to] else self.value[to].max())
        if not self.solved[row]:
            self.proven[row] = max(self.proven[row], self.proven[to] - 1)

    def replay(self, rounds=50):
        """Experience replay: go over every remembered move again with the same rule, so
        news travels back quickly."""
        tried, to = self.leads_to >= 0, np.maximum(self.leads_to, 0)
        for _ in range(rounds):
            onward = np.where(self.solved[to], 0, self.value[to].max(-1))
            value = np.where(tried, -1 + onward, self.value)
            proven = np.where(tried, self.proven[to] - 1, -np.inf).max(1)
            proven = np.where(self.solved, 0, np.maximum(self.proven, proven))
            same = np.array_equal(value, self.value) and np.array_equal(proven, self.proven)
            self.value, self.proven = value, proven
            if same:
                break

    def lessons(self, sharpness=4):
        """Positions worth teaching: those where hope and proof agree, so no untried move
        could still turn out better. What is taught comes from proof only: a move counts
        for as much as the best finish that has really been played through it."""
        tried, to = self.leads_to >= 0, np.maximum(self.leads_to, 0)
        via_proof = np.where(tried, self.proven[to] - 1, -np.inf)
        out = []
        for i in np.flatnonzero(~self.solved & (self.value.max(1) == self.proven)):
            e = np.exp(sharpness * (via_proof[i] - self.proven[i]))
            out.append((self.positions[i], e / e.sum()))
        return out


class Learner:
    def __init__(self, puzzle, seed=1, practice_moves=120, study_steps=40, rate=0.01,
                 curiosity=0.1, notes=16, drill_up_to=4, patience=15, create_network=None):
        self.puzzle, self.rng = puzzle, np.random.default_rng(seed)
        self.practice_moves, self.study_steps, self.rate = practice_moves, study_steps, rate
        self.curiosity, self.drill_up_to, self.patience = curiosity, drill_up_to, patience
        # To try another kind of network, pass create_network(puzzle, rng). It must return an
        # object with ranked(position), learn(batch, rate) and shake_up(rng).
        make = create_network or (lambda p, rng: Network(p.symbols, len(p.moves), rng, notes))
        self.network = make(puzzle, self.rng)
        self.books, self.failures, self.total_moves = {}, {}, 0

    def attempt(self, size, position=None):
        """The network plays alone. If the rules refuse its favourite move it tries the next
        one. Coming back to an earlier position means it is going in circles, and since it
        always answers the same way it would never get out: attempt over."""
        position = position or self.puzzle.start(size)
        seen, events, refused, moves = {position}, [], 0, 0
        while not self.puzzle.is_solved(position):
            for move in self.network.ranked(position):
                landed = self.puzzle.play(position, move)
                events.append((position, move, landed))
                if landed:
                    break
                refused += 1
            moves += 1
            position = landed
            if position in seen:
                return dict(size=size, events=events, moves=moves, refused=refused, solved=False)
            seen.add(position)
        return dict(size=size, events=events, moves=moves, refused=refused, solved=True)

    def practice(self, size):
        """Trial and error from scrambled positions, writing every result in the notebook."""
        puzzle, rng = self.puzzle, self.rng
        if size not in self.books:
            self.books[size] = Notebook(puzzle, size)
        book = self.books[size]
        position = None
        for _ in range(self.practice_moves):
            while position is None or puzzle.is_solved(position):
                position = puzzle.scramble(size, rng)
            row = book.row(position)
            if rng.random() < self.curiosity:
                move = int(rng.integers(len(puzzle.moves)))
            else:  # the most promising move, picking among ties at random
                move = int(rng.choice(np.flatnonzero(book.value[row] == book.value[row].max())))
            landed = puzzle.play(position, move)
            book.write(row, move, landed or position)
            position = landed or position
            self.total_moves += 1
        book.replay()

    def study(self):
        """The network studies the notebooks, giving every size equal attention."""
        shelves = [lessons for lessons in (b.lessons() for b in self.books.values()) if lessons]
        for _ in range(self.study_steps if shelves else 0):
            batch = []
            for i in range(64):
                shelf = shelves[i % len(shelves)]
                batch.append(shelf[int(self.rng.integers(len(shelf)))])
            self.network.learn(batch, self.rate)

    def agreement(self, size):
        """Share of the notebook's positions where the network picks the notebook's best move."""
        lessons = self.books[size].lessons() if size in self.books else []
        if not lessons:
            return 0
        # two moves can be equally good, and either one counts
        return sum(w[self.network.ranked(p)[0]] >= w.max() - 1e-9 for p, w in lessons) / len(lessons)

    def moves_needed(self, position):
        result = self.attempt(len(position), position)
        return result["moves"] if result["solved"] and not result["refused"] else np.inf

    def found_shortcut(self, result, samples=150):
        """Self-check, with no outside help: at points along its own route, and from some
        scrambled positions, would one different move and then carrying on have been quicker?"""
        positions = []
        for _ in range(samples):
            positions.append(self.puzzle.scramble(result["size"], self.rng))
            positions.append(result["events"][int(self.rng.integers(len(result["events"])))][0])
        for position in positions:
            if self.puzzle.is_solved(position):
                continue
            usual = self.moves_needed(position)
            if usual == np.inf:
                return True
            for move in range(len(self.puzzle.moves)):
                landed = self.puzzle.play(position, move)
                if landed and 1 + self.moves_needed(landed) < usual:
                    return True
        return False

    def mastered(self, result):
        """Ready for a bigger puzzle? It must be solved cleanly and pass the self-check. Small
        sizes (up to drill_up_to) must also be practised until the network agrees with the
        notebook everywhere. The true minimum is never consulted."""
        if not result["solved"] or result["refused"]:
            return False
        if result["size"] <= self.drill_up_to and self.agreement(result["size"]) < 1:
            return False
        return not self.found_shortcut(result)

    def round(self, size):
        """One iteration: play alone, and if that was not good enough, practise and study."""
        result = self.attempt(size)
        result["mastered"] = self.mastered(result)
        if not result["mastered"]:
            self.failures[size] = self.failures.get(size, 0) + 1
            self.practice(size)
            result["shaken"] = self.failures[size] % self.patience == 0
            if result["shaken"]:
                self.network.shake_up(self.rng)
            self.study()
        return result
