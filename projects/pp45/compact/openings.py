"""Replace only our opening move. Use archived development deals, never confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pp45.arena import save
from pp45.engine import deal,show
from pp45.player import View,label
from .generate import OUT
from .lock9 import choose,strict,only_net
from .contest import rival
from challenge.stats import _metric


def try_first(pair):
    seed=pair[0]["seed"]
    s=deal(seed)
    g=pair[s.turn]
    v=View.from_state(s)
    seat=v.seat
    arm={"V9":choose(v),"V2-max":rival(v,"V2"),"net":only_net(v),"strict":strict(v)}
    if arm['V9']!=g['steps'][0] or g['seat']!=seat:raise ValueError('Development baseline changed')
    outcomes={arm["V9"]:[int(g['winner']==seat),g['score']]}
    for idx in sorted(set(arm.values())-outcomes.keys()):
        t=s.play(v.actions[idx])
        while t.winner is None:
            u=View.from_state(t)
            j=0 if len(u.actions)==1 else choose(u) if t.turn==seat else rival(u,'K8')
            t=t.play(u.actions[j])
        outcomes[idx]=[int(t.winner==seat),t.scores[seat]]
    return dict(seed=seed,hand=show(v.hand),arms={k:[j,label(v.actions[j]),*outcomes[j]] for k,j in arm.items()})


def summarize(rows):
    result={}
    for k in ("V2-max","net","strict"):
        diffs=[(r["arms"]["V9"],r["arms"][k]) for r in rows]
        def diff(index):return _metric([a[index]-b[index] for a,b in diffs],draws=20000,seed=551311)
        result[k]=dict(changed=sum(a[0]!=b[0] for a,b in diffs),win=diff(2),net=diff(3))
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',action='store_true')
    a=ap.parse_args()
    src=OUT/"d9t"/"games.jsonl"
    path=OUT/'opening9.json'
    digest=sha256(src.read_bytes()).hexdigest()
    if a.run and not path.exists():
        pairs=[json.loads(line) for line in src.read_text().splitlines()[:2400]]
        with ProcessPoolExecutor(5) as pool:rows=list(pool.map(try_first,pairs,chunksize=10))
        save(path,dict(source_sha256=digest,summary=summarize(rows),rows=rows))
    d=json.loads(path.read_text())
    if digest!=d["source_sha256"] or d['summary']!=summarize(d['rows']):raise ValueError('Archive changed')
    for key,row in d['summary'].items():print(key,row)
