"""Pre-existing development deals and conditional ending benchmark only."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import fmean
import json
from pp45.engine import deal,show
from pp45.arena import save
from pp45.player import View,label
from phase2.late import _corpus
from .study import load
from .student import ROOT,OUT
from .stats import _metric
from .confirm import BATCHES


@lru_cache(maxsize=10)
def original(name):
    folder=OUT/name
    return [json.loads(line) for line in (folder/"games.jsonl").read_text().splitlines()]


def initial(name,i):
    g=original(name)[i]
    return g[g[0]["first"]]


def opening(i):
    from .match import pick
    cfg=BATCHES["A"]
    baseline=initial("dev7",i)
    seed=baseline["seed"]
    s=deal(seed)
    v=View.from_state(s)
    agent=load(cfg["weights"])
    q=agent.infer(v)[0]
    arm={"V7":baseline["steps"][0],"V2-max":pick(v,"V2")[0],"V6-network":max(range(len(q)),key=q.__getitem__),
         "V5-search":initial("dev5b",i)["steps"][0],"V6-search":initial("dev6",i)["steps"][0]}
    results={arm["V7"]:[int(baseline["winner"]==s.turn),baseline["score"]]}
    for j in set(arm.values())-set(results):
        t=s.play(v.actions[j])
        while t.winner is None:
            w=View.from_state(t)
            if len(w.actions)==1:idx=0
            elif w.seat==v.seat:idx=agent.choose(w,**cfg["search"])
            else:idx=pick(w,"K8")[0]
            t=t.play(w.actions[idx])
        results[j]=[int(t.winner==s.turn),t.scores[s.turn]]
    return dict(seed=seed,hand=show(v.hand),arms={k:[j,label(v.actions[j]),*results[j]] for k,j in arm.items()})


def endings():
    data=json.loads((ROOT.parent/"phase2_data"/"late-benchmark.json").read_text())
    cfg=BATCHES["A"]
    agent=load(cfg["weights"])
    rows=[]
    for (seed,v),old in zip(_corpus(128),data["rows"],strict=True):
        if seed!=old["seed"]:raise ValueError("Corpus changed")
        i=agent.choose(v,**cfg["search"])
        item=old["action_values"][i]
        if item["action"]!=label(v.actions[i]):raise ValueError("Action changed")
        loss=old["best"]-item["best_response_value"]
        rows.append(dict(seed=seed,hand=show(v.hand),opponent=v.opp_n,chosen=item["action"],
                         optimal=old["best_moves"],v7_loss=loss,v2_loss=old["v2_loss"]))
    summary={}
    for group in (2,3):
        r=[a for a in rows if a["opponent"]==group]
        summary[str(group)]={k:dict(optimal=sum(a[k]<1e-9 for a in r),mean=fmean(a[k] for a in r),
                                     maximum=max(a[k] for a in r)) for k in ("v7_loss","v2_loss")}
    return dict(rows=rows,summary=summary)


def summarize(rows):
    s={}
    for name in rows[0]["arms"]:
        a=[r["arms"]["V7"] for r in rows]
        b=[r["arms"][name] for r in rows]
        change=[x[0]!=y[0] for x,y in zip(a,b)]
        s[name]=dict(n=len(rows),changed=sum(change),singles=sum(x[1].startswith("单") for x in b),
                     win_rate=fmean(x[2] for x in b),net=fmean(x[3] for x in b),
                     win_delta=_metric([x[2]-y[2] for x,y in zip(a,b)],draws=20000,seed=55003),
                     net_delta=_metric([x[3]-y[3] for x,y in zip(a,b)],draws=20000,seed=55003))
    return s


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    path=OUT/"conditional.json"
    report=endings()
    if args.run:save(path,report)
    if report!=json.loads(path.read_text()):raise ValueError("Changed ending diagnostics")
    print(report["summary"],flush=True)
    path=OUT/"opening.json"
    if args.run:
        rows=[]
        with ProcessPoolExecutor(args.workers) as pool:
            for row in pool.map(opening,range(900),chunksize=5):
                rows.append(row)
                if len(rows)%100==0:print(len(rows),flush=True)
        save(path,dict(rows=rows,summary=summarize(rows),delta="V7 minus replacement, only first move changed"))
    report=json.loads(path.read_text())
    if report["summary"]!=summarize(report["rows"]):raise ValueError("Changed opening diagnostics")
    print(report["summary"],flush=True)


if __name__=="__main__":main()
