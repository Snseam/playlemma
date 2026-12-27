"""Verify development counterfactuals with matching opponents and untouched V7 controls."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.doudizhu import paired, v7_audit

HERE = Path(__file__).resolve().parent


def audit_game(seed, name, side, record):
    reasons = dict(record["overrides"])
    advisor = reasons.pop("win_advisor", 0)
    if type(advisor) is not int or advisor < 0 or sum(reasons.values())+advisor > record["turns"][side]:
        raise ValueError("invalid advisor count")
    v7_audit.replay(seed, name, side, {**record, "overrides": reasons})
    return advisor


def compare(data, first, n):
    stats = Counter()
    changes = []
    controls, tests = [], []
    for seed, rec in zip(range(first, first+n), map(json.loads, data.splitlines()), strict=True):
        if seed != rec["seed"]:
            raise ValueError("bad development deal")
        l = seed%3
        delta = [0, 0]
        for side, control, trial in zip(range(2), rec["control"], rec["test"], strict=True):
            v7_audit.replay(seed, "ResNet", side, control)
            count = audit_game(seed, "ResNet", side, trial)
            if bool(count) != (trial["actions"] != control["actions"]):
                raise ValueError("unexplained policy divergence")
            if not count:
                continue
            stats["changed_games"] += 1
            stats["interventions"] += count
            a, b = [(1-2*side)*r["scores"][l] for r in (control, trial)]
            delta[0] += int(b > 0)-int(a > 0)
            delta[1] += b-a
            role = "farmers" if side else "landlord"
            stats[role+"_changed"] += 1
            stats[role+"_wins_delta"] += int(b > 0)-int(a > 0)
            stats[role+"_net_delta"] += b-a
            stats["loss_to_win"] += a < 0 < b
            stats["win_to_loss"] += b < 0 < a
        changes.append(delta)
        controls.append(rec["control"])
        tests.append(rec["test"])
    return dict(games=n*4, events=stats, delta_wp=paired._estimate([a/2 for a,b in changes]),
                delta_net=paired._estimate([b/2 for a,b in changes]),
                control=paired.summary(controls), candidate=paired.summary(tests),
                sha256=sha256(data).hexdigest())


if __name__ == "__main__":
    for name, first, n in (("v8pilot",83000001,16), ("v8dev",83001001,256)):
        data = gzip.decompress((HERE/(name+".jsonl.gz")).read_bytes())
        if compare(data, first, n) != json.loads((HERE/(name+"_audit.json")).read_text()):
            raise ValueError("development evidence changed")
        print("verified", name, n)
