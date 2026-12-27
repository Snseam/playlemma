"""Lock seed windows and check unordered physical seat hands before looking at game outcomes."""
import gzip
import json
import os
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic, time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import PP, deal, check
from check import frozen

WINDOWS = dict(pilot=(971000001, 8), clock=(974000001, 1300),
               a=(972000001, 1024), b=(973000001, 1024))


def end_at(seconds):
    left = float(os.environ.get("PP45_BATCH_END", time()+seconds)) - time()
    deadline = monotonic()+min(left, seconds)
    check(deadline)
    return deadline


def read(path):
    return json.loads(path.read_bytes())


def signature(seed):
    return tuple(sorted(deal(seed).hands))


def old_seeds():
    hashes, prior = frozen()
    v12, v13, v14 = [PP/f"v{n}_data" for n in (12, 13, 14)]
    groups = dict(v12_v13_formal_v14_fleet=prior)
    def sets(name):
        return groups.setdefault(name, set())
    with gzip.open(v12/"olddev.gz") as f:
        sets("v12_train").update(json.loads(row)[0] for row in f)
    for f in v12.glob("league/r*/records.jsonl"):
        sets("v12_train").update(json.loads(row)[0] for row in f.read_text().splitlines())
    for m in read(v12/"fit2/report.json")["data"]:
        sets("v12_train").update(range(m["start"], m["start"]+m["deals"]))
    if len(groups["v12_train"]) != read(v12/"trace.json")["training_including_validation"]:
        raise ValueError("Incomplete training inventory")
    for path in (PP/"fleet_v12_data/results").glob("*/jobs.json"):
        m = read(path)
        sets("v12_fleet").update(range(m["start"], m["start"]+m["deals"]))
    for start, n in ((707000001,2048), (708200001,3072), (707100001,4096), (707300001,8192)):
        sets("v12_dev_source_ranges").update(range(start, start+n))
    with gzip.open(v13/"traces.gz") as f:
        sets("v13_train").update(json.loads(row)[0]["seed"] for row in f)
    for path in (v13/"dev").glob("*.jsonl"):
        sets("v13_dev").update(json.loads(r)["games"][0]["seed"] for r in path.read_text().splitlines())
    if len(groups["v13_train"]) != 12288 or len(groups["v13_dev"]) != 2048:
        raise ValueError("Incomplete Specialist inventory")
    for path in [*v12.glob("*/timing.json"), v13/"timing.json", *v14.glob("clock*.json"),
                 v14/"heldtime.json", v14/"packedtime.json"]:
        obj = read(path)
        sets("timing").update(r["seed"] for r in obj.get("rows", obj.get("samples", [])))
    for file in ("protocol.json", "followup.json"):
        obj = read(PP/"league13_data"/file)
        for _, start, n in obj["pairs"]:
            sets("league13").update(range(start, start+n))
        sets("league13").update(obj.get("prefixes", []))
    for start, n in ((961000001,8),(962000001,256),(963000001,256),(966000001,46),
                     (967000001,5730),(968000001,1300),(871000001,96),(891000001,4096),(892000001,4096)):
        sets("round1_and_opening_reservations").update(range(start, start+n))
    return hashes, groups


def main():
    end = end_at(100)
    t = monotonic()
    groups = {k:set(range(s,s+n)) for k, (s,n) in WINDOWS.items()}
    new = set.union(*groups.values())
    cards = set(map(signature, new))
    if len(new) != sum(map(len, groups.values())) or len(new) != len(cards):
        raise ValueError("New windows overlap")
    hashes, older = old_seeds()
    seen = set.union(*older.values())
    if seen & new:
        raise ValueError("Historical seed overlap")
    for i, seed in enumerate(seen):
        if not i % 1024:
            check(end)
        if signature(seed) in cards:
            raise ValueError("Historical hand overlap")
    manifests = {}
    for name, seeds in groups.items():
        records = [(s, deal(s).turn, deal(s).hands) for s in sorted(seeds)]
        manifests[name] = sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    report = dict(windows=WINDOWS, new_deals=len(cards), previous_deals=len(seen),
                  historical_groups={k:len(v) for k,v in older.items()}, frozen_files=hashes,
                  seed_overlap=0, unordered_hand_pair_overlap=0, deal_hashes=manifests)
    print(json.dumps(report, indent=2))
    print("elapsed", round(monotonic()-t, 2), file=sys.stderr)


if __name__ == "__main__":
    main()
