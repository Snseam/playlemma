"""Independent local research data. Only referee actions are saved for replay."""
import json
from pathlib import Path
from time import perf_counter
from benchmarks.guandan import run
from benchmarks.guandan.frontier.external import DanLM, DanZero

HERE = Path(__file__).resolve().parent
TRAIN = (85200001, 260)
DEV = (85210001, 65)


def schedule(split):
    first, n = TRAIN if split == "train" else DEV
    for i in range(n):
        pair = "DanLM-DanLM" if i % 5 else "DanLM-DanZero"
        yield pair, first+i, 2+i%13, (i//5)%2


def collect():
    run.PLAYERS.update(DanLM=DanLM(), DanZero=DanZero())
    start = perf_counter()
    for split in ("train", "validation"):
        path = HERE / f"{split}.jsonl"
        with path.open("x") as f:
            for i, case in enumerate(schedule(split)):
                row = run.game(*case)
                print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                if i % 26 == 25:
                    print(split, i+1, round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    collect()
