"""Reuse the eight predetermined public endgames with the frozen V7 policy."""
import argparse
from hashlib import sha256
import json
from pp45.arena import save
from phase2.public_endings import PublicTree,rational_response
from .confirm import BATCHES
from .study import load
from .student import OUT,ROOT


def report():
    cfg=BATCHES["A"]
    agent=load(cfg["weights"])
    cases=[]
    for source in ("public_endings.json","public_three.json"):
        path=ROOT.parent/"phase2_data"/source
        data=json.loads(path.read_text())
        for case in data["cases"]:
            tree=PublicTree(case["public"])
            p=tree.policy(chooser=lambda v:agent.choose(v,**cfg["search"]))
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
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    path=OUT/"endings.json"
    summary=report()
    if args.write:save(path,summary)
    if json.loads(path.read_text())!=summary:raise ValueError("Changed subgame results")
    print(summary["worlds"])
