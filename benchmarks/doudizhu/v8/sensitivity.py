"""Post-hoc diagnostics only. Neither sample size nor acceptance depends on them."""
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from benchmarks.doudizhu.v7_verify import estimate

DIR = Path(__file__).with_name("evidence")


def sign(counts):
    n = counts[0] + counts[2]
    tail = sum(comb(n, i) for i in range(min(counts[0], counts[2]) + 1))
    return min(1.0, float(Fraction(2 * tail, 2 ** n)))


def summarize(pairs):
    wins = [int(a > 0) + int(b > 0) for a, b in pairs]
    nets = [a + b for a, b in pairs]
    counts = Counter(wins)
    best = max(nets)
    # Remove exactly one most favorable pair. Do not select a game within a pair.
    rest = nets.copy()
    rest.remove(best)
    return dict(wins=sum(wins), games=2*len(pairs), split=counts[1],
                both_won=counts[2], both_lost=counts[0], sign_p=sign(counts),
                win_credit=estimate(wins), team_net=estimate(nets),
                largest_favorable_sum=best, without_one_best_pair_net=estimate(rest))


def inspect():
    protocol = (DIR / "protocol.json").read_bytes()
    schedule = json.loads(protocol)["schedule"]
    pairs, seen, stats = defaultdict(list), set(), {}
    for stage in ("primary", "transfer"):
        report = json.loads((DIR / (stage + ".json")).read_bytes())
        if report["protocol"] != sha256(protocol).hexdigest() or report["stage"] != stage:
            raise ValueError("different protocol or stage")
        for batch in report["batches"]:
            path = DIR / f"{stage}-{batch['offset']:05}.games.jsonl.gz"
            raw = gzip.decompress(path.read_bytes())
            if sha256(raw).hexdigest() != batch["games_sha256"]:
                raise ValueError("trace digest differs")
            for row in map(json.loads, raw.splitlines()):
                seed, name = row["seed"], row["rival"]
                first, size = schedule[name]
                if ((seed, name) in seen or not first <= seed < first+size
                        or (name == "ResNet") != (stage == "primary")):
                    raise ValueError("duplicate or unscheduled pair")
                seen.add((seed, name))
                first_leg, second_leg = row["pair"]
                seat = seed % 3
                if any(g["landlord"] != seat or sum(g["scores"]) for g in row["pair"]):
                    raise ValueError("seat or score mismatch")
                pairs[name].append((first_leg["scores"][seat],
                                    sum(t for i,t in enumerate(second_leg["scores"]) if i != seat)))
        for name, result in report["results"].items():
            check = summarize(pairs[name])
            if len(pairs[name]) != schedule[name][1] or any(
                    check[k] != result[k] for k in ("games", "win_credit", "team_net")):
                raise ValueError("wrong sample or aggregate")
            stats[name] = check
    if set(stats) != set(schedule):
        raise ValueError("missing opponent")
    adjusted = 0.0
    for i, entry in enumerate(sorted(stats.values(), key=lambda d: d["sign_p"])):
        adjusted = max(adjusted, min(1.0, (len(stats)-i) * entry["sign_p"]))
        entry["holm_sign_p"] = adjusted
    return dict(unique_deals=len({s for s, _ in seen}), pairs=len(seen),
                protocol=sha256(protocol).hexdigest(), groups=stats)


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2, sort_keys=True))
