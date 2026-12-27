"""Only replay paths on which V8 acted. V8.1 can suppress a V8 intervention, never create a new one."""
import gzip
import json
import os
from pathlib import Path
import signal
import sys
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import championship, paired, v7_lock
from benchmarks.doudizhu.v8 import diagnose, guarded

HERE = Path(__file__).resolve().parent


def ablate(path, stop):
    signal.alarm(120)
    v7_lock.verify()
    data = gzip.decompress((HERE/"v8dev.jsonl.gz").read_bytes())
    start = monotonic()
    reruns = 0
    with patch.object(championship.v7, "Policy", new=guarded.Policy), path.open("x") as out:
        for event in map(json.loads, data.splitlines()):
            for side, old in enumerate(event["test"]):
                if old["overrides"].get("win_advisor"):
                    if stop.exists() or os.getloadavg()[0] > 24:
                        raise SystemExit("STOP or host busy")
                    event["test"][side] = championship.match(event["seed"], "ResNet", side)
                    reruns += 1
            print(json.dumps(event, separators=(",",":")), file=out, flush=True)
    print(paired.dumps(dict(replayed=reruns, reused=512-reruns, replay_s=round(monotonic()-start,3),
                            audit=diagnose.compare(path.read_bytes(),83001001,256))))


if __name__ == "__main__":
    ablate(Path(sys.argv[1]), Path(sys.argv[2]))
