"""Verify the independent Windows sampling run and evaluate a frozen sampling choice."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

from openings import SIZE, exact_cpu, query, referee, sha


def selector(folder):
    rows = json.loads((folder/"jobs.json").read_bytes())
    digest = sha(folder/"jobs.json")
    stats = defaultdict(list)
    for i, (row, line) in enumerate(zip(rows, (folder/"counts.jsonl").read_bytes().splitlines(), strict=True)):
        key, index, a, both = json.loads(line)
        if key != digest or index != i:
            raise ValueError("Opening counter identity")
        for desc in keys(row):
            stats[desc].append(SIZE*both-a*a)
    return {k: sum(v)<0 for k,v in stats.items() if len(v)>=24}, {row["seed"] for row in rows}


def keys(row):
    # Use only public features. Unseen four-of-a-kinds affect the chance of
    # both complementary hands having a bomb even without a higher run.
    return [(row["kind"], row["length"], row["high"], row["stock"].count(4)), (row["kind"],)]


def inputs(start, n):
    rows = [query(seed)[0] for seed in range(start, start+n)]
    return json.dumps(rows, separators=(",", ":")).encode()


def verify(training, root, start, count):
    selection, seen = selector(training)
    path = root / "run"
    meta = json.loads((path/"receipt.json").read_bytes())
    if (meta["count"] != count or sha(root/"jobs.json") != meta["digest"]
            or sha(path/"sample.json") != meta["result"]
            or sha(Path(__file__).with_name("sampler.cjs")) != meta["file"]):
        raise ValueError("Invalid receipt")
    if sha256(inputs(start, count)).hexdigest()!=meta["digest"]:
        raise ValueError("Rebuilt query digest mismatch")
    results = json.loads((path/"sample.json").read_bytes())
    reps = meta["repetitions"]
    mse = defaultdict(list)
    exact = defaultdict(list)
    checks = chosen = 0
    for i, (x, xx, y, yy) in zip(range(count), results, strict=True):
        row, move = query(start+i)
        if row["seed"] in seen:
            raise ValueError("Overlapping seeds")
        if i%64 == 0:
            referee(row, move)
            checks += 16
        a, both = exact_cpu(row)
        p = a/SIZE
        iid = p*(1-p)/72
        paired = (p+both/SIZE-2*p*p)/72
        use_pair = next((selection[k] for k in keys(row) if k in selection), False)
        chosen += use_pair
        for name, total, sq, risk in (("iid", x, xx, iid), ("paired", y, yy, paired),
                                      ("selected", y, yy, paired) if use_pair else ("selected", x, xx, iid)):
            if not (0 <= total <= 72*reps and total**2 <= sq*reps and sq <= 72*total):
                raise ValueError("Moment range violation")
            mse[name].append((sq-144*p*total)/(reps*72**2)+p*p)
            exact[name].append(risk)
    def summary(d):
        return {name: math.sqrt(fmean(vals)) for name, vals in d.items()}
    return dict(meta, start=start, train_sha=sha(training/"counts.jsonl"), paired_by_rule=chosen,
                referee_checks=checks, exact_rmse=summary(exact), observed_rmse=summary(mse))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("prepare","verify"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--training", type=Path)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    a = ap.parse_args()
    if a.op == "prepare":
        a.folder.mkdir(exist_ok=False)
        (a.folder/"jobs.json").write_bytes(inputs(a.start, a.count))
        print(sha(a.folder/"jobs.json"))
    else:
        print(json.dumps(verify(a.training, a.folder, a.start, a.count), indent=2))
