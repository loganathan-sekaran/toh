import itertools

import numpy as np

from scalable.hanoi import Hanoi, fewest_moves
from scalable.learner import Learner, Network

puzzle = Hanoi()


def test_rules():
    assert puzzle.play((0, 0), 1) == (0, 2)   # smallest disc goes A to C
    assert puzzle.play((0, 2), 1) is None     # big disc cannot land on it
    assert puzzle.play((0, 0), 3) is None     # peg B is empty


def test_fewest_moves_matches_brute_force():
    for size in (1, 2, 3, 4):
        goal = (2,) * size
        found, queue = {goal: 0}, [goal]
        while queue:  # moves are reversible, so search outwards from the goal
            p = queue.pop(0)
            for m in range(6):
                n = puzzle.play(p, m)
                if n and n not in found:
                    found[n] = found[p] + 1
                    queue.append(n)
        assert len(found) == 3 ** size
        assert all(fewest_moves(p) == d for p, d in found.items())


def test_gradient_matches_numerical():
    batch = [((0, 2, 1), np.array([0.7, 0.1, 0.2, 0, 0, 0])), ((1,), np.array([0, 0, 0, 1.0, 0, 0]))]
    make = lambda: Network(3, 6, np.random.default_rng(3), notes=5)
    probe = make()
    probe.learn(batch, 0)
    for k, name in enumerate(("change", "answer")):
        for index in itertools.islice(np.ndindex(getattr(probe, name).shape), 0, None, 17):
            def loss_at(shift):
                net = make()
                getattr(net, name)[index] += shift
                net.sharpen()
                return net.learn(batch, 0)
            slope = (loss_at(1e-5) - loss_at(-1e-5)) / 2e-5
            assert abs(probe.adam[k][0][index] / 0.1 - slope) < 1e-6  # first Adam step stores 0.1 * gradient


def test_lessons_only_teach_truly_best_moves():
    for seed in range(1, 6):
        learner = Learner(puzzle, seed=seed)
        for size in (1, 2, 3, 3, 4, 4):
            learner.practice(size)
            for position, wanted in learner.books[size].lessons():
                landed = puzzle.play(position, int(wanted.argmax()))
                assert landed and fewest_moves(landed) == fewest_moves(position) - 1


def test_learns_and_the_rule_carries_to_100_discs():
    for seed in (1, 2, 3):
        learner, size = Learner(puzzle, seed=seed), 1
        for _ in range(200):
            result = learner.round(size)
            if result["mastered"]:
                assert result["moves"] == 2 ** size - 1
                size += 1
                if size > 8:
                    break
        assert size == 9
        for _ in range(200):
            p = puzzle.scramble(100, learner.rng)
            landed = puzzle.play(p, learner.network.ranked(p)[0])
            assert landed and fewest_moves(landed) == fewest_moves(p) - 1
