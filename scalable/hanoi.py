"""Tower of Hanoi. The learner only talks to a puzzle through this class, so a
different puzzle needs another class like this one and nothing else.

A position is a tuple of peg numbers, LARGEST disc first: (0, 0, 2) means the two
largest discs are on peg 0 and the smallest is on peg 2.
"""

MOVES = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]  # same order as toh.py


class Hanoi:
    symbols = 3  # each disc is described by one of 3 peg numbers
    moves = MOVES

    def start(self, size):
        return (0,) * size

    def scramble(self, size, rng):
        return tuple(int(p) for p in rng.integers(0, 3, size))

    def is_solved(self, position):
        return all(peg == 2 for peg in position)

    def play(self, position, move):
        """The new position, or None if the rules forbid the move."""
        source, target = MOVES[move]
        top = lambda peg: max((i for i, p in enumerate(position) if p == peg), default=-1)
        disc = top(source)  # last in the tuple = smallest = on top
        if disc < 0 or top(target) > disc:
            return None
        return position[:disc] + (target,) + position[disc + 1:]


def fewest_moves(position):
    """The true minimum number of moves. ONLY for marking the learner's work.
    The learner never calls it."""
    target, total = 2, 0
    for i, peg in enumerate(position):
        if peg != target:
            total += 2 ** (len(position) - 1 - i)
            target = 3 - peg - target
    return total
