"""What was the first different decision on each V8.1/HyperDou pair? Descriptive only."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json

from benchmarks.doudizhu.v7 import lines
from benchmarks.doudizhu.v8.base_match import DIR, FIRST
from projects.doudizhu.rules import cards, deal


def inspect(mode):
    raw = gzip.decompress((DIR / (mode+".jsonl.gz")).read_bytes())
    if sha256(raw).hexdigest() != json.loads((DIR/(mode+".json")).read_bytes())["games_sha256"]:
        raise ValueError("unexpected games")
    groups = defaultdict(Counter)
    examples = []
    for row in map(json.loads,raw.splitlines()):
        a,b = row["pair"]
        if a["actions"] == b["actions"]:
            groups["unchanged"]["pairs"] += 1
            continue
        state = deal(row["seed"])
        for i in a["bids"]:
            state = state.step(i)
        for step,(x,y) in enumerate(zip(a["actions"],b["actions"])):
            if x != y:
                break
            state = state.step(x)
        else:
            raise ValueError("one game was a strict prefix of another")
        v = state.actor()
        side = int(v.seat != v.landlord)
        chosen, original = (v.actions[j] for j in ((y,x) if side else (x,y)))
        allowed, reason = lines(v)
        if allowed is None:
            reason = "win_advisor"
        if not row["pair"][side]["changes"].get(reason):
            raise ValueError("unexplained first change")
        signed = a["scores"][v.landlord], -b["scores"][v.landlord]
        total = sum(signed)
        group = groups[reason]
        group["pairs"] += 1
        group["net_sum"] += total
        group["landlord_first"] += 1-side
        group["farmers_first"] += side
        group["double_win"] += min(signed)>0
        group["double_loss"] += max(signed)<0
        if total:
            examples.append(dict(seed=row["seed"], step=step, side=side, reason=reason,
                                 combined_net=total, candidate=[chosen.label,*cards(chosen.cards)],
                                 original=[original.label,*cards(original.cards)]))
    examples.sort(key=lambda row:row["combined_net"])
    if sum(r["net_sum"] for r in groups.values()) != sum(r["combined_net"] for r in examples):
        raise ArithmeticError("accounting error")
    return dict(first_difference=groups, low=examples[:3], high=examples[-3:])


if __name__ == "__main__":
    print(json.dumps({mode:inspect(mode) for mode in FIRST}, indent=2, ensure_ascii=False))
