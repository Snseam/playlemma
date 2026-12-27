"""One low-priority process on macOS. Only the PerfectDou codec uses an isolated guest."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time
from unittest.mock import patch

from benchmarks.doudizhu import championship, v7_lock


def snapshot():
    own = resource.getrusage(resource.RUSAGE_SELF)
    return dict(platform="macOS", at=round(time.monotonic(), 3),
                load=round(os.getloadavg()[0], 2), priority=os.getpriority(os.PRIO_PROCESS, 0),
                cpu_s=round(own.ru_utime + own.ru_stime, 3), python=platform.python_version(),
                rss_peak_mib=round(own.ru_maxrss / 2**20, 1))


def run(directory, first, n, stop, deadline):
    if (sys.platform != "darwin" or first < v7_lock.FIRST or not 1 <= n <= 1024
            or sum(len(v7_lock.rivals(i)) for i in range(first, first+n)) > 1536):
        raise ValueError("invalid schedule or platform")
    def timeout(*_):
        raise TimeoutError("single-process time budget")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    v7_lock.verify(Path(championship.__file__))
    if stop.exists() or time.time() >= deadline:
        raise SystemExit("stopped before launch")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    directory.mkdir()
    with ExitStack() as ctx, (directory/"games.jsonl").open("x", buffering=1) as out, (
            directory/"monitor.jsonl").open("x", buffering=1) as log:
        print(json.dumps(snapshot()), file=log)
        if "PerfectDou" in v7_lock.rivals(first):
            from benchmarks.doudizhu.apple.bridge import Guest
            guest = Guest()
            ctx.callback(guest.close)
            ctx.enter_context(patch.object(championship, "codec", new=lambda: guest))
        for seed in range(first, first+n):
            if stop.exists() or time.time() >= deadline:
                raise SystemExit("stopped before next deal")
            if (seed-first) % 8 == 0:
                r = snapshot()
                print(json.dumps(r), file=log)
                if r["load"] > 24 or r["rss_peak_mib"] > 1000:
                    raise SystemExit("host resource cap")
            for rival in v7_lock.rivals(seed):
                event = championship.duplicate((seed, rival))
                print(json.dumps(event, separators=(",", ":")), file=out)
            if (seed+1-first) % 128 == 0:
                print("completed", seed+1-first, flush=True)
        print(json.dumps(snapshot()), file=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("deals", type=int)
    parser.add_argument("--stop", type=Path, required=True)
    parser.add_argument("--deadline", type=int, required=True)
    args = parser.parse_args()
    run(args.output, args.start, args.deals, args.stop, args.deadline)
