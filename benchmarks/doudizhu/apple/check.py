"""Re-run the interrupted Linux prefix without using it as another statistical sample."""
from collections import Counter
import gzip
import json
import os
import signal
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import championship, v7_lock
from benchmarks.doudizhu.apple.bridge import Guest
from benchmarks.doudizhu.v7_probes import DEV


def check():
    signal.alarm(180)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    v7_lock.verify()
    raw = gzip.decompress((DEV/"halted01.games.jsonl.gz").read_bytes())
    start = monotonic()
    rows, differ = Counter(), []
    turns = 0
    guest = Guest()
    try:
        with patch.object(championship, "codec", new=lambda: guest):
            for row in map(json.loads, raw.splitlines()):
                fresh = championship.duplicate((row["seed"], row["rival"]))
                rows[row["rival"]] += 1
                for x in row, fresh:
                    for g in x["pair"]:
                        del g["time_ns"]
                if row != fresh:
                    differ.append([row["seed"], row["rival"]])
                turns += sum(len(g["actions"]) for g in row["pair"])
    finally:
        guest.close()
    report = dict(seconds=round(monotonic()-start, 3), pairs=rows, games=2*sum(rows.values()),
                  actions=turns, differences_excluding_time=differ)
    print(json.dumps(report, indent=2))
    if differ:
        raise ValueError("inspect cross-platform differences before use")


if __name__ == "__main__":
    check()
