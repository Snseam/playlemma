"""Independent opening latency, not the game cache or a per-move timeout."""
import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic, perf_counter_ns, thread_time_ns
import ctypes as C

from run import Race, Specialist, deep, View, deal, check, digest, np
from gpu.sample_fast import sample_hands


def summarize(rows):
    result = {}
    for name in ("deep", "specialist", "race"):
        result[name] = {}
        for j, metric in enumerate(("cpu_ms", "wall_ms")):
            ms = np.array([row[name][j] for row in rows]) / 1e6
            result[name][metric] = dict(mean=float(ms.mean()), median=float(np.median(ms)),
                p95=float(np.quantile(ms, .95)), over20=int((ms > 20).sum()))
    return result


def run(start, n, warm, out):
    t = monotonic()
    end = t + 540
    check(end)
    out.mkdir(exist_ok=False, parents=True)
    race = Race()
    blank = (C.c_float * len(race.params))()
    actors = [("deep", deep.choose), ("specialist", Specialist()), ("race", race)]
    rng = Random(start)
    path = out/"samples.jsonl"
    with path.open("x") as stream:
        for offset in range(-warm, n):
            check(end)
            seed = start + offset
            view = View.from_state(deal(seed))
            rng.shuffle(actors)
            row = dict(seed=seed, order=[k for k, _ in actors])
            for name, actor in actors:
                sample_hands.cache_clear()
                for buf in (blank, race.params):
                    if not race.roller.lib.fast11_init(buf, len(buf)):
                        raise ValueError("Cold continuation cache reset failed")
                wall, cpu = perf_counter_ns(), thread_time_ns()
                action = actor(view)
                row[name] = [thread_time_ns()-cpu, perf_counter_ns()-wall, action]
            if row["deep"][2] != row["specialist"][2]:
                raise ValueError("Specialist disagreed at opening")
            if offset >= 0:
                print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)
            if (offset+1) % 200 == 0:
                print(offset+1, round(monotonic()-t, 2), flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["seed"] for r in rows] != list(range(start, start+n)):
        raise ValueError("Missing samples")
    report = dict(start=start, count=n, warm=warm, summary=summarize(rows), sha256=digest(path),
                  elapsed_s=monotonic()-t, changed=sum(r["race"][2] != r["deep"][2] for r in rows))
    (out/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=968000101)
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--warm", type=int, default=100)
    a = parser.parse_args()
    run(a.start, a.count, a.warm, a.out)
