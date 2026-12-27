"""Predeclare disjoint fresh deals. Compute only the initial deep decision until reach."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from time import monotonic, process_time
from reach import HERE, View, check, deal, end_at, digest, read, next_view, candidates, Player, weight
from preflight import old_seeds, WINDOWS, signature
from v12 import deep

PLAN = {"pilot": (980000001,128), "a": (981000001,2048), "b": (982000001,2048)}


def window(name):
    start, n = PLAN[name]
    return range(start, start+n)


def fingerprint(seeds):
    return sha256(json.dumps([(s, deal(s).turn, deal(s).hands) for s in seeds]).encode()).hexdigest()


def preflight():
    end = end_at(80)
    hashes, older = old_seeds()
    prior = set.union(*older.values())
    for start, n in WINDOWS.values():
        prior.update(range(start, start+n))
    prior.update(range(975600000,975607694))
    new = {s for name in PLAN for s in window(name)}
    hands = {signature(s) for s in new}
    if prior & new or len(hands) != sum(n for _, n in PLAN.values()):
        raise ValueError("Duplicate seed or complete deal")
    for i, seed in enumerate(prior):
        if not i%1024:
            check(end)
        if signature(seed) in hands:
            raise ValueError("Repeated initial hands")
    return dict(plan=PLAN, previous=len(prior), fresh=len(hands), duplicate_seeds=0,
                duplicate_unordered_hands=0, frozen_files=hashes, reference_multiple=16,
                hashes={name:fingerprint(window(name)) for name in PLAN})


def scan(name, folder):
    end = end_at(450)
    t, c = monotonic(), process_time()
    if fingerprint(window(name)) != read(HERE/"preflight.json")["hashes"][name]:
        raise ValueError("Preflight not satisfied")
    root = Player(weight("root","sha256"))
    counts = Counter()
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/"openings.jsonl"
    with path.open("x") as f:
        for i, seed in enumerate(window(name)):
            check(end)
            s = deal(seed)
            lead = deep.choose(View.from_state(s))
            kind = s.actions()[lead].kind
            counts["deals"] += 1
            counts["open_"+kind] += 1
            v = next_view(s, lead)
            ids = []
            if v is not None:
                counts["forced"] += 1
                counts["forced_"+kind] += 1
                ids, _ = candidates(v, root)
                if len(ids) > 1:
                    counts["eligible"] += 1
                    counts["eligible_"+kind] += 1
            print(json.dumps(dict(seed=seed, lead=lead, ids=ids), separators=(",",":")), file=f, flush=True)
            if (i+1)%512 == 0:
                print(name, i+1, round(monotonic()-t, 2), flush=True)
    return dict(counts=counts, input_sha=digest(HERE/"preflight.json"), sha=digest(path),
                wall_s=monotonic()-t, cpu_s=process_time()-c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["preflight", *PLAN])
    args = p.parse_args()
    if args.name == "preflight":
        result, path = preflight(), HERE/"preflight.json"
    else:
        folder = HERE/args.name
        result, path = scan(args.name,folder), folder/"reach.json"
    with path.open("x") as out:
        print(json.dumps(result, indent=2), file=out)
    print(result, flush=True)
