"""Model replay from compressed traces; numerical disagreement aborts at its first occurrence."""
import argparse
from collections import Counter
from contextlib import ExitStack
import os
import signal
import sys
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import championship, paired
from benchmarks.doudizhu.v8 import guarded, league


def replay(stage, offset, limit):
    league.verify()
    records, _ = league.archived(stage, replay=False)
    if not 0 <= offset < len(records) or not 1 <= limit <= min(1200, len(records)-offset):
        raise ValueError("choose a valid window of 1..1200 pairs")
    records = records[offset:offset+limit]
    turns, pairs = 0, Counter()
    started = monotonic()
    signal.alarm(590)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(championship.v7, "Policy", new=guarded.Policy))
        if sys.platform == "darwin" and any(r["rival"]=="PerfectDou" for r in records):
            from benchmarks.doudizhu.apple.bridge import Guest
            guest = Guest()
            ctx.callback(guest.close)
            ctx.enter_context(patch.object(championship, "codec", new=lambda:guest))
        for row in records:
            fresh = championship.duplicate((row["seed"], row["rival"]))
            pairs[row["rival"]] += 1
            for wanted, actual in zip(row["pair"],fresh["pair"],strict=True):
                actual["time_ns"] = wanted["time_ns"]
                turns += len(actual["actions"])
            if fresh != row:
                raise ValueError(f"different decisions on {row['seed']}/{row['rival']}")
    return dict(stage=stage,offset=offset,limit=limit,games=2*limit,actions=turns,pairs=pairs,
                discrepancies=0,seconds=round(monotonic()-started,3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["primary","transfer"])
    parser.add_argument("offset",type=int)
    parser.add_argument("count",type=int)
    args = parser.parse_args()
    print(paired.dumps(replay(args.stage,args.offset,args.count)))
