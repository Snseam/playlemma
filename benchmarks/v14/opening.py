"""Equal-rollout opening pilot. Only a public View reaches the selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as C
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
import shutil
from statistics import fmean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "projects/pp45"
sys.path.insert(0, str(ARCHIVE))
from challenge.student import H, I, M, pack
from compact.policy import Player
from pp45.engine import DECK, deal, remove, show
from pp45.player import View, label
from v12.accelerator import Fast
from v12.deep import spec

PLAN = json.loads((HERE / "protocol.json").read_bytes())
ARMS = PLAN["arms"]
N = PLAN["audit_worlds"]
MODELS = PLAN["audit_models"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(folder):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required")
    path = folder / "e11.so"
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-fvisibility=hidden",
                    "-shared", "-fPIC", str(HERE / "shutout.cpp"), "-o", str(path)], check=True)
    shutil.copyfile(path, folder / "small5.so")


class Roller(Fast):
    def __init__(self, binary, weights):
        self.lib = C.CDLL(str(binary))
        self.lib.fast11_init.argtypes = [C.POINTER(C.c_float), I]
        self.lib.fast11_evaluate.argtypes = [H, H, I, C.POINTER(M), C.POINTER(I), C.POINTER(M),
                                             I, C.POINTER(H), I, C.POINTER(I), C.POINTER(I)]
        self.lib.opening_shutouts.argtypes = [H, C.POINTER(M), I, C.POINTER(H), I, C.POINTER(I)]
        data = weights.read_bytes()
        params = (C.c_float * (len(data)//4)).from_buffer_copy(data)
        if not self.lib.fast11_init(params, len(params)):
            raise ValueError("Invalid continuation weights")

    def audit(self, v, ids, hands):
        _, hand, _, _, _, actions = self._args(v, ids)
        worlds = (H * len(hands))(*map(pack, hands))
        totals = (I * len(ids))()
        raw = self.evaluate(v, ids, hands)
        if not self.lib.opening_shutouts(hand, actions, len(ids), worlds, len(hands), totals):
            raise ValueError("Shutout evaluation failed")
        return [[sum(points), signs.count(1), count, sum(x <= -15 for x in points)]
                for (points, signs), count in zip(raw, totals, strict=True)]


def initialize(folder):
    global root, rollers
    cfg = spec()["matches"][0]["first"]
    small = "compact_data/small-5.bin"
    manifest = json.loads((ARCHIVE / "SHA256SUMS.json").read_bytes())
    for path, expected in [(cfg["root"], cfg["sha256"]), (cfg["roller"], cfg["roller_sha"]),
                           (small, manifest[small])]:
        if digest(ARCHIVE / path) != expected:
            raise ValueError(path)
    root = Player(ARCHIVE / cfg["root"])
    rollers = {name: Roller(folder / (name + ".so"), ARCHIVE / file)
               for name, file in [("e11", cfg["roller"]), ("small5", small)]}


def cases():
    seed, seen = PLAN["first_seed"], set()
    while len(seen) < PLAN["openings"]:
        v = View.from_state(deal(seed))
        if len(v.actions) >= PLAN["min_legal"] and v.hand not in seen:
            seen.add(v.hand)
            yield seed, v
        seed += 1


def sample(hand, domain, count):
    rng = Random(PLAN[domain] + show(hand))
    other = remove(DECK, hand)
    return [tuple(sorted(rng.sample(other, 15))) for _ in range(count)]


def select(v):
    q = root.infer(v, (), 0)[0]
    ids = sorted(range(len(q)), key=lambda i: (-q[i], i))
    hands = sample(v.hand, "selection_domain", max(a["worlds"] for a in ARMS.values()))
    sums = {}
    for key, arm in ARMS.items():
        first = ids[:arm["top"]]
        by_model = [rollers[m].evaluate(v, first, hands[:arm["worlds"]]) for m in arm["models"]]
        sums[key] = [sum(sum(points) for points, _ in rows) for rows in zip(*by_model, strict=True)]
    return ids, sums


def run_one(case):
    seed, v = case
    ids, sums = select(v)
    worlds = sample(v.hand, "audit_domain", N)
    audit = {m: rollers[m].audit(v, ids, worlds) for m in MODELS}
    return dict(seed=seed, hand=show(v.hand), ids=ids, moves=[label(v.actions[i]) for i in ids],
                selection=sums, audit=audit)


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def interval(values):
    d = 1.96 * stdev(values) / sqrt(len(values))
    return [round(fmean(values) + sign*d, 6) for sign in (-1, 1)]


def summarize(rows):
    metrics = {name: [] for name in ARMS}
    coverage = {6: 0, 12: 0}
    total = agreement = 0
    for (seed, v), r in zip(cases(), rows, strict=True):
        ids = r["ids"]
        if (r["seed"] != seed or r["hand"] != show(v.hand)
                or sorted(ids) != list(range(len(v.actions)))
                or r["moves"] != [label(v.actions[i]) for i in ids]):
            raise ValueError(f"Opening mismatch {seed}")
        if set(r["audit"]) != set(MODELS) or set(r["selection"]) != set(ARMS):
            raise ValueError("Missing model or arm")
        total += len(ids)
        winners = []
        for model in MODELS:
            audit = r["audit"][model]
            if len(audit) != len(ids):
                raise ValueError("Incomplete audit")
            for points, wins, shuts, lows in audit:
                if not (abs(points) <= 60*N and 0 <= shuts <= wins <= N and 0 <= lows <= N):
                    raise ValueError("Invalid outcome counts")
            winners.append(argmax([a[0] for a in audit]))
        agreement += len(set(winners)) == 1
        pooled = [[sum(t)/(N*len(MODELS)) for t in zip(*actions, strict=True)]
                  for actions in zip(*(r["audit"][m] for m in MODELS), strict=True)]
        best = max(x[0] for x in pooled)
        for k in coverage:
            coverage[k] += any(x[0] == best for x in pooled[:k])
        for key, arm in ARMS.items():
            sums = r["selection"][key]
            if len(sums) != arm["top"] or arm["top"]*arm["worlds"]*len(arm["models"]) != PLAN["budget"]:
                raise ValueError("Selection budget mismatch")
            j = argmax(sums)
            metrics[key].append(dict(rank=j+1, regret=best-pooled[j][0],
                                     **dict(zip(PLAN["audit_endpoints"], pooled[j], strict=True))))
    stats = {}
    for key, chosen in metrics.items():
        ref = metrics["six"]
        delta = [x["net"]-b["net"] for x, b in zip(chosen, ref, strict=True)]
        stats[key] = dict(means={k: round(fmean(x[k] for x in chosen), 6) for k in chosen[0]},
                          changed=sum(x["rank"] != b["rank"] for x, b in zip(chosen, ref, strict=True)),
                          outside_six=sum(x["rank"] > 6 for x in chosen),
                          mean_net_vs_six=round(fmean(delta), 6), ci95_net_vs_six=interval(delta))
    return dict(openings=len(rows), last_seed=rows[-1]["seed"], actions=total,
                selection_rollouts=PLAN["budget"]*len(rows)*len(ARMS),
                audit_rollouts=total*N*len(MODELS), reference_hits={str(k): v for k, v in coverage.items()},
                first_rank_agreement=agreement, arms=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="Write to an empty directory")
    group.add_argument("--rerun", action="store_true", help="Recompute inference and compare all rows")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    folder = args.out or HERE / "data"
    raw, report = folder / "openings.jsonl", folder / "summary.json"
    if args.out:
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            parser.error("Output directory must be empty")
    if args.out or args.rerun:
        with TemporaryDirectory() as tmp:
            build(Path(tmp))
            with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(Path(tmp),)) as pool:
                payload = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False)+"\n"
                                  for r in pool.map(run_one, cases())).encode()
        if args.out:
            raw.write_bytes(payload)
        elif raw.read_bytes() != payload:
            raise ValueError("Recomputed openings differ")
    result = summarize([json.loads(line) for line in raw.read_bytes().splitlines()])
    result["hashes"] = {p.name: digest(p) for p in (raw, HERE / "protocol.json", HERE / "shutout.cpp")}
    if args.out:
        report.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    if json.loads(report.read_bytes()) != result:
        raise ValueError("Aggregate mismatch")
    print(f"Opening pilot: {result['openings']} hands, {result['actions']} legal actions, "
          f"{result['audit_rollouts']} audit rollouts")


if __name__ == "__main__":
    main()
