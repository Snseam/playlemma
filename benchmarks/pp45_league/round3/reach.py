"""Count naturally reached public forced-pass histories in original deep controls."""
import json
from pathlib import Path
import sys
from collections import Counter
from time import monotonic
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"round2"))
from preflight import end_at, read
from run import check, deal, View, digest, PP
from pp45.engine import PASS
from compact.nine import finish
from compact.policy import Player
from v11.policy import shortlist
from research.pp45_league.opening import CFG, weight

PHASE = CFG["alt"]["renew"]


def next_view(state, lead):
    """Only the referee tests reach. No hidden cards enter the policy."""
    move = state.actions()[lead]
    if move.kind not in ("single","pair"):
        return None
    after = state.play(move)
    if after.actions() != (PASS,):
        return None
    return View.from_state(after.play(PASS))


def candidates(view, root):
    if len(view.actions) == 1 or finish(view, True) is not None:
        return [], []
    q = root.infer(view, (), 0)[0]
    return shortlist(view, q, PHASE["top"], PHASE["cut"], 0), q


def main():
    end = end_at(30)
    root = Player(weight("root", "sha256"))
    out = {}
    seen = set()
    for folder in ("dev-a", "dev-b", "round2/a", "round2/b"):
        f = HERE.parent/folder
        report = read(f/"summary.json")["report"]
        path = f/"games.jsonl"
        if digest(path) != report["sha256"]:
            raise ValueError("Changed control source")
        counts = Counter()
        hits = []
        for line in path.read_text().splitlines():
            check(end)
            r = json.loads(line)
            seed = r["seed"]
            if seed in seen:
                raise ValueError("Repeated control deal")
            seen.add(seed)
            a, b = r["games"]["deep"]["control"]
            if a["steps"] != b["steps"] or a["steps"][0] != r["base"]:
                raise ValueError("Expected identical deep paths")
            s = deal(seed)
            kind = s.actions()[r["base"]].kind
            counts["deals"] += 1
            counts["open_"+kind] += 1
            v = next_view(s, r["base"])
            if v is not None:
                if a["steps"][1] != 0 or v.opp_n != 15:
                    raise ValueError("Bad historical pass")
                counts["forced_"+kind] += 1
                counts["forced"] += 1
                ids, _ = candidates(v, root)
                if len(ids) > 1:
                    if a["steps"][2] not in ids:
                        raise ValueError("Unexpected deep candidate")
                    counts["eligible_"+kind] += 1
                    counts["eligible"] += 1
                    hits.append(seed)
        out[folder] = dict(counts=counts, seeds=hits)
    totals = sum((v["counts"] for v in out.values()), Counter())
    print(json.dumps(dict(batches=out, totals=totals, rate=totals["eligible"]/totals["deals"],
                          rare_below=.01, phase=PHASE), indent=2))


if __name__ == "__main__":
    main()
