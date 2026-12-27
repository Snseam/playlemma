"""Post-hoc coverage of V8.2 delayed finishes. No new deals and no policy changes."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import signal
import sys

from benchmarks.doudizhu.v8 import ceiling, certified
from benchmarks.doudizhu.v8.v83 import trial
from projects.doudizhu.rules import deal


def summarize(mode, root=None):
    path=trial.DIR / (mode+".jsonl.gz")
    raw=gzip.decompress(path.read_bytes())
    report=json.loads((trial.DIR/(mode+".json")).read_bytes())
    if sha256(raw).hexdigest()!=report["games_sha256"]:
        raise ValueError("wrong source")
    totals=Counter()
    delayed=[]
    for n,row in enumerate(map(json.loads,raw.splitlines())):
        if root and n%32==0:
            trial.permit(root)
            trial.monitor()
        for side,g in enumerate(row["control"]):
            state=deal(row["seed"])
            for i in g["bids"]:
                state=state.step(i)
            had_delay=False
            for step,i in enumerate(g["actions"]):
                if int(state.turn!=state.landlord)==side:
                    v=state.actor()
                    if len(v.actions)>1 and any(m.cards==v.hand for m in v.actions):
                        totals["finish_available"]+=1
                        if ceiling.constraints(v)[1]=="defer":
                            totals["defer"]+=1
                            delay=v.actions[i].cards!=v.hand
                            totals["delay_moves"]+=delay
                            if v.target is not None:
                                category="responding"
                            elif sum(v.counts)-len(v.hand)>12:
                                category="too_many_unseen"
                            elif certified.guard(v) is None:
                                category="no_proof"
                            else:
                                category="proved"
                            totals[category]+=1
                            if delay and not had_delay:
                                had_delay=True
                                score=(1-2*side)*g["scores"][v.landlord]
                                delayed.append(dict(seed=row["seed"],side=side,step=step,
                                                    category=category,actual_net=score))
                state=state.step(i)
    if totals["proved"]!=report["stats"]["triggered"] and report["stats"]["changed"]==0:
        raise ValueError("unexpected certificate count")
    return dict(mode=mode,counts=totals,first_delay_by_game=delayed,
                delayed_games=len(delayed),lost_after_delay=sum(x["actual_net"]<0 for x in delayed))


if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else None
    if root:
        from time import time
        cap=min(60,trial.permit(root),int(trial.END-105-time()))
        if cap<1:
            raise SystemExit("insufficient time")
        signal.alarm(cap)
    trial.verify()
    print(json.dumps([summarize(mode,root) for mode in trial.SCHEDULE],indent=2))
