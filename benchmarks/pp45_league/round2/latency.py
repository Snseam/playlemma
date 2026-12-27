"""Measure single-threaded opening decisions on a separate shuffled-order corpus."""
import argparse
import ctypes as C
import json
from pathlib import Path
from random import Random
from time import monotonic, perf_counter_ns, thread_time_ns
from experiment import locked, Paired, check, deep, Specialist, View, deal, np, HERE, digest, end_at
from gpu.sample_fast import sample_hands

WARM = 100
NAMES = ("deep", "specialist", "paired")


def describe(ms):
    return dict(mean=float(ms.mean()), median=float(np.median(ms)),
                p95=float(np.quantile(ms, .95)), over20=int((ms > 20).sum()))


def summarize(rows):
    start, size = locked("clock")
    if [r["seed"] for r in rows] != list(range(start+WARM, start+size)):
        raise ValueError("Wrong clock positions")
    if any(set(r["order"]) != set(NAMES) or r["deep"][2] != r["specialist"][2] for r in rows):
        raise ValueError("Invalid clock comparison")
    stats, comparisons = {}, {}
    for k in NAMES:
        stats[k] = {metric:describe(np.asarray([r[k][j] for r in rows])/1e6)
                    for j, metric in enumerate(("cpu_ms", "wall_ms"))}
    rng = np.random.default_rng(270201)
    for name in NAMES[:2]:
        comparisons[name] = {}
        for j, metric in enumerate(("cpu_ms", "wall_ms")):
            differences = np.asarray([r["paired"][j] - r[name][j] for r in rows])/1e6
            means = np.concatenate([differences[rng.integers(0,len(rows),(100,len(rows)))].mean(1)
                                    for _ in range(100)])
            comparisons[name][metric] = dict(mean=float(differences.mean()),
                                            ci95=np.quantile(means, [.025,.975]).tolist())
    return dict(start=start+WARM, count=len(rows), warmup=WARM, stats=stats,
                delta_ms=comparisons, changed=sum(r["deep"][2] != r["paired"][2] for r in rows),
                passes_mean=all(stats["paired"][m]["mean"] <= stats[k][m]["mean"]
                                for k in NAMES[:2] for m in ("cpu_ms","wall_ms")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"clock")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    end = end_at(510)
    start, n = locked("clock")
    path = args.out/"samples.jsonl"
    t = monotonic()
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
        actor = Paired()
        blank = (C.c_float*len(actor.params))()
        policies = dict(deep=deep.choose, specialist=Specialist(), paired=actor)
        order, rng = list(NAMES), Random(start)
        with path.open("x") as f:
            for i in range(n):
                check(end)
                v = View.from_state(deal(start+i))
                rng.shuffle(order)
                row = dict(seed=start+i, order=order)
                for name in order:
                    check(end)
                    sample_hands.cache_clear()
                    for buf in (blank, actor.params):
                        if not actor.roller.lib.fast11_init(buf, len(buf)):
                            raise ValueError("Cannot reset continuation cache")
                    wall, cpu = perf_counter_ns(), thread_time_ns()
                    action = policies[name](v)
                    row[name] = [thread_time_ns()-cpu, perf_counter_ns()-wall, action]
                if i >= WARM:
                    print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                if (i+1-WARM) % 200 == 0:
                    print(i+1-WARM, round(monotonic()-t, 2), flush=True)
    info = summarize([json.loads(line) for line in path.read_text().splitlines()])
    info["sha256"] = digest(path)
    summary = args.out/"summary.json"
    if args.verify:
        if info != json.loads(summary.read_text())["report"]:
            raise ValueError("Bad clock report")
    else:
        summary.write_text(json.dumps(dict(report=info,elapsed_s=monotonic()-t), indent=2)+"\n")
    print(info)


if __name__ == "__main__":
    main()
