"""Train in the terminal and watch every attempt.

    python -m scalable.train                  # 1 to 8 discs
    python -m scalable.train --show-moves     # also print each move of each attempt
    python -m scalable.train --notes 4        # try a network that is too small
"""
import argparse

import numpy as np

from .hanoi import Hanoi, fewest_moves
from .learner import Learner

PEGS = "ABC"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discs", type=int, default=8, help="stop after this size is learned")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rate", type=float, default=0.01, help="learning rate")
    p.add_argument("--curiosity", type=float, default=0.1, help="share of random practice moves")
    p.add_argument("--practice-moves", type=int, default=120)
    p.add_argument("--notes", type=int, default=16, help="network memory")
    p.add_argument("--max-attempts", type=int, default=300)
    p.add_argument("--show-moves", action="store_true")
    a = p.parse_args()

    puzzle = Hanoi()
    learner = Learner(puzzle, seed=a.seed, rate=a.rate, curiosity=a.curiosity,
                      practice_moves=a.practice_moves, notes=a.notes)
    size = 1
    for attempt in range(1, a.max_attempts + 1):
        r = learner.round(size)
        if not r["solved"]:
            outcome = "failed: went in circles"
        else:
            outcome = f"solved in {r['moves']} (fewest possible {2 ** size - 1})"
            if r["refused"]:
                outcome += f", with {r['refused']} illegal tries"
        print(f"attempt {attempt:3d} | {size} discs | {outcome}" + ("  -> next size" if r["mastered"] else ""))
        if a.show_moves:
            for position, move, landed in r["events"]:
                source, target = puzzle.moves[move]
                print(f"      {PEGS[source]} to {PEGS[target]}" + ("" if landed else "  (not allowed)"))
        if r["mastered"]:
            size += 1
            if size > a.discs:
                break
    else:
        print(f"\nStopped after {a.max_attempts} attempts, still on {size} discs.")
        return

    print(f"\nLearned 1 to {a.discs} discs with {learner.total_moves} practice moves.")
    practised = sorted(learner.books)
    print(f"Sizes it needed practice on: {practised}. The rest worked first time.")
    for big in (20, 50):
        good = 0
        for _ in range(500):
            position = puzzle.scramble(big, learner.rng)
            landed = puzzle.play(position, learner.network.ranked(position)[0])
            good += puzzle.is_solved(position) or bool(landed and fewest_moves(landed) == fewest_moves(position) - 1)
        print(f"Best move chosen in {good / 5:.1f}% of 500 random positions with {big} discs.")


if __name__ == "__main__":
    main()
