"""Compare the independent public NumPy port against moves from a prior upstream PyTorch/Rust run."""
import json
from collections import Counter
import sys
from pathlib import Path

from benchmarks.doudizhu.hyper import Actor
from projects.doudizhu.rules import deal


def check(path, limit):
    counters = Counter()
    for line in path.read_text().splitlines()[:limit]:
        row = json.loads(line)
        for side, trace in enumerate(row["games"]):
            actors = [Actor() for _ in range(3)]
            state = deal(row["seed"])
            while state.landlord is None:
                state = state.step(int(state.turn == row["seed"] % 3))
            for i in trace["actions"]:
                v = state.actor()
                if int(v.seat != v.landlord) != side:
                    j = actors[v.seat].choose(v)
                    counters["actions"] += 1
                    counters["differ"] += i != j
                    counters["nontrivial"] += len(v.actions) > 1
                    if i != j:
                        print("difference", row["seed"], len(v.history), v.actions[i], v.actions[j])
                state = state.step(i)
            if state.turn is not None:
                raise ValueError("incomplete reference")
            counters["games"] += 1
    return counters


if __name__ == "__main__":
    print(check(Path(sys.argv[1]), int(sys.argv[2])))
