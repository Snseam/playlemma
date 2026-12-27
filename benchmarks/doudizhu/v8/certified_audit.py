"""Retroactive impact of an exact maximin certificate. Not a fresh league test."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import paired
from benchmarks.doudizhu.v8 import base_match, ceiling_eval, certified, league
from projects.doudizhu.rules import cards, deal, settle
from research.doudizhu.trump_witness import evidence, verify, worlds

HERE = league.HERE / "v83"


def prove(v):
    states, weights = worlds(v)
    examples = []
    for proof,hypothesis,w in evidence(v):
        scores = verify(hypothesis,proof)
        examples.append(dict(owner=proof.owner,trump=cards(proof.trump.cards),mass=w,
                             hands=list(map(cards,hypothesis.hands)),
                             team_points=[scores[i] for i in range(len(v.actions))]))
    return dict(seat=v.seat,counts=v.counts,hand=cards(v.hand),bid=v.bid,
                actions=[[m.label,*cards(m.cards)] for m in v.actions],
                worlds=len(states), physical=sum(weights), witnesses=examples)


def analyze(mode, generate,stop,deadline):
    data = gzip.decompress((ceiling_eval.DIR/(mode+".jsonl.gz")).read_bytes())
    original = json.loads((ceiling_eval.DIR/(mode+".json")).read_bytes())
    if sha256(data).hexdigest()!=original["games_sha256"]:
        raise ValueError("changed development data")
    stats = Counter()
    changes = []
    prior = monotonic()
    logs = HERE/(mode+".jsonl.gz")
    report = HERE/(mode+".json")
    old = None if generate else iter(map(json.loads,gzip.decompress(logs.read_bytes()).splitlines()))
    for row in map(json.loads,data.splitlines()):
        if stop:
            league.alive(stop,deadline)
            if os.getloadavg()[0]>24:
                raise SystemExit("host busy")
        for side, g in enumerate(row["pair"]):
            stats["games"] += 1
            state = deal(row["seed"])
            for i in g["bids"]:
                state = state.step(i)
            for step,i in enumerate(g["actions"]):
                j = None
                if int(state.turn!=state.landlord)==side and state.target is None:
                    j = certified.guard(state.actor())
                if j is not None:
                    stats["certified"] += 1
                if j is None or j==i:
                    state = state.step(i)
                    continue
                if generate:
                    with patch.object(base_match.guarded,"Policy",certified.Policy), patch.object(
                            base_match.play,"AuctionPolicy",certified.AuctionPolicy):
                        new = base_match.leg(row["seed"],side,mode)
                else:
                    new = next(old)["fresh"]
                if (new["actions"]!=g["actions"][:step]+[j] or new["bids"]!=g["bids"] or
                        new["scores"]!=settle(state.step(j))["scores"]):
                    raise ArithmeticError("unexpected model replay")
                base_match.leg(row["seed"],side,mode,new)
                current, revised = [(1-2*side)*x["scores"][state.landlord] for x in (g,new)]
                stats["team_net_change"] += revised-current
                stats["wins_change"] += int(revised>0)-int(current>0)
                stats["higher_score"] += revised>current
                stats["lower_score"] += revised<current
                changes.append(dict(seed=row["seed"],side=side,step=step,old_index=i,new_index=j,
                                    old_net=current,new_net=revised,proof=prove(state.actor()),fresh=new))
                break
    raw = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in changes).encode()
    summary = dict(mode=mode,stats=stats,changed_games=len(changes),
                   games_sha256=sha256(data).hexdigest(),evidence_sha256=sha256(raw).hexdigest())
    if generate:
        HERE.mkdir(exist_ok=True)
        with logs.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
        with report.open("x") as f:
            f.write(paired.dumps(dict(summary,seconds=round(monotonic()-prior,3))))
    else:
        ref = json.loads(report.read_bytes())
        ref.pop("seconds")
        if ref!=summary or raw!=gzip.decompress(logs.read_bytes()):
            raise ValueError("different certificates")
    print(paired.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--stop",type=Path)
    parser.add_argument("--deadline",type=int)
    args = parser.parse_args()
    league.verify()
    if json.loads(ceiling_eval.LOCK.read_bytes()) != ceiling_eval.protocol():
        raise ValueError("changed inputs")
    signal.alarm(180)
    for m in ceiling_eval.START:
        analyze(m,args.write,args.stop,args.deadline)
