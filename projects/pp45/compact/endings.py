"""Fixed conditional subgames, separate from head-to-head evaluation."""
from argparse import ArgumentParser
from hashlib import sha256
from statistics import fmean
import json
from pp45.engine import show
from pp45.arena import save
from pp45.player import label
from phase2.late import _corpus
from phase2.public_endings import PublicTree,rational_response
from .generate import ROOT,OUT
from .lock9 import choose


def fixed():
    data=json.loads((ROOT.parent/"phase2_data"/"late-benchmark.json").read_text())
    rows=[]
    for (seed,v),old in zip(_corpus(128),data["rows"],strict=True):
        if seed!=old["seed"]:raise ValueError("Corpus changed")
        i=choose(v)
        item=old["action_values"][i]
        if item["action"]!=label(v.actions[i]):raise ValueError("Action changed")
        loss=old["best"]-item["best_response_value"]
        rows.append(dict(seed=seed,hand=show(v.hand),opponent=v.opp_n,chosen=item["action"],
            optimal=old["best_moves"],v9_loss=loss,v2_loss=old["v2_loss"]))
    summary={}
    for group in (2,3):
        r=[a for a in rows if a["opponent"]==group]
        summary[str(group)]={k:dict(optimal=sum(a[k]<1e-9 for a in r),mean=fmean(a[k] for a in r),
                                     maximum=max(a[k] for a in r)) for k in ("v9_loss","v2_loss")}
    return dict(rows=rows,summary=summary)


def report():
    cases=[]
    for source in ("public_endings.json","public_three.json"):
        path=ROOT.parent/"phase2_data"/source
        for case in json.loads(path.read_text())["cases"]:
            tree=PublicTree(case["public"])
            p=tree.policy(chooser=choose)
            u=rational_response(tree,p,0)
            l=rational_response(tree,p,1)
            actual=tree.evaluate(p)
            gap=(u-l)/2
            if abs(float(gap)-actual['exploitability'])>=1e-10:raise ValueError("inconsistent response")
            digest=sha256(bytes(row.index(1) for row in p)).hexdigest()
            row=dict(source=case["source"],counts=case["public"]["counts"],worlds=len(tree.roots),
                     nodes=len(tree.nodes),choices=len(tree.keys),policy_sha256=digest,upper=str(u),lower=str(l),
                     gap=str(gap),numeric=float(gap),same_as_v4=p==case["policies"]["v4"]["policy"],
                     v4=case["policies"]["v4"]["rational"]["exploitability"],
                     v2max=case["policies"]["v2max"]["rational"]["exploitability"])
            cases.append(row)
            print(row["source"],row["gap"],flush=True)
            del tree
    return dict(games=cases,worlds=sum(c["worlds"] for c in cases),
                definition="Half the sum of the two exact unilateral BR gains, conditioned on public legality.")


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    for name,fn in [("conditional9",fixed),("endings9",report)]:
        path=OUT/(name+".json")
        summary=fn()
        if args.write and not path.exists():save(path,summary)
        if json.loads(path.read_text())!=summary:raise ValueError("Changed subgame results")
        print(name,summary.get('summary',summary.get("worlds")))
