"""Head-to-head development comparison; identical start/contract in all four games."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import championship, paired, v7_lock
from benchmarks.doudizhu.v8 import policy

HERE = Path(__file__).resolve().parent


@contextmanager
def candidate():
    with patch.object(championship.v7, "Policy", new=policy.Policy):
        yield


def run(first, n, path, stop):
    if not 83000001 <= first <= first+n-1 < 83010001:
        raise ValueError("development range only")
    v7_lock.verify(Path(championship.__file__))
    signal.alarm(400)
    start = monotonic()
    controls, tests, changed = [], [], 0
    with path.open("x") as out:
        for seed in range(first, first+n):
            if stop.exists() or os.getloadavg()[0] > 24:
                raise SystemExit("STOP or host busy")
            a = championship.duplicate((seed,"ResNet"))
            with candidate():
                b = championship.duplicate((seed,"ResNet"))
            for g, h in zip(a['pair'], b['pair']):
                if g["actions"] != h["actions"] and not h["overrides"].get("win_advisor"):
                    raise ValueError("unexplained change")
                changed += g["actions"] != h["actions"]
            row = dict(seed=seed, control=a["pair"], test=b["pair"])
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            controls.append(a["pair"])
            tests.append(b["pair"])
    print(paired.dumps(dict(first=first, n=n, v7=paired.summary(controls), v8=paired.summary(tests),
                            changed_games=changed, elapsed=round(monotonic()-start,3),
                            sha256=sha256(path.read_bytes()).hexdigest())))


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
