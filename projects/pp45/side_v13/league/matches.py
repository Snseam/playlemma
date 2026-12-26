"""Development only. Common prefixes are deterministic and cached within one deal."""
from .history import OUT,encode,read,digest,interested
from v13.evidence import write,ROOT
from v13.compact import Specialist
from v12.deep import choose
from league13.player import League,D
from league13.stats import summary,metric
from pp45.engine import deal
from pp45.player import View
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json,time
class Extra(Specialist):
    def __init__(self):
        super().__init__()
        self.coef=np.asarray(read(OUT/'fixed.json')['weights'])
    def weights(self,v,hands):
        assert interested(v)
        q=encode(v,hands)@self.coef
        w=np.exp(q-q.max())
        return .02+.98*w/w.mean()
def init():
    global actors
    actors={'league':League('safe'),'specialist':Specialist(),'deep':choose,'extra':Extra()}
def family(name,v):
    if name=='deep' or v.opp_n>3:return 'deep'
    if name in ('league','extra') and len(v.hand)<=3:return 'league'
    if name=='extra' and interested(v):return 'extra'
    return 'specialist'
def batch(start):
    results=[]
    for seed in range(start,start+4):
        record={};cache={}
        for op in ['deep','specialist']:
            for version in ['league','extra']:
                pair=[]
                for seat in (0,1):
                    s=deal(seed);first=s.turn;steps=[]
                    while s.winner is None:
                        v=View.from_state(s);i=0
                        if len(v.actions)>1:
                            name=family(op if s.turn!=seat else version,v)
                            if (name,v) not in cache:cache[name,v]=actors[name](v)
                            i=cache[name,v]
                            assert type(i)==int and 0<=i<len(v.actions)
                        s=s.play(v.actions[i]);steps.append(i)
                    pair.append(dict(seed=seed,seat=seat,first=first,steps=steps,winner=s.winner,score=s.scores[seat],
                                     left=list(map(len,s.hands)),bombs=list(s.bombs)))
                record[version+'-'+op]=pair
        results.append(record)
    return results
def score(rows):
    result={k:summary([r[k] for r in rows],draws=20000) for k in rows[0]}
    for op in ['deep','specialist']:
        diff=[];changes=0
        for r in rows:
            x=r['extra-'+op];y=r['league-'+op]
            changes+=int(x!=y)
            diff.append([sum(int(a['winner']==a['seat'])-int(b['winner']==b['seat']) for a,b in zip(x,y))/2,
                         sum(a['score']-b['score'] for a,b in zip(x,y))/2])
        result['change-'+op]=dict(deals_changed=changes,win=metric(np.array(diff)[:,0]),net=metric(np.array(diff)[:,1]))
    return result
if __name__=='__main__':
    assert read(D/'choice.json')['tag']=='safe'
    files=[D/'choice.json',D/'safe.npz',OUT/'fixed.json',OUT/'matches.py',OUT/'history.py',ROOT/'league13/player.py',ROOT/'v13/compact.py']
    start=757050001;n=768
    plan=dict(start=start,deals=n,opponents=['deep','specialist'],label='development, not timing',
              hashes={str(p.relative_to(ROOT)):digest(p) for p in files})
    planfile=OUT/'plan.json'
    if planfile.exists():assert read(planfile)==plan
    else:write(planfile,plan)
    path=OUT/'games.jsonl'
    rows=[json.loads(s) for s in path.open()] if path.exists() else []
    assert len(rows)%4==0 and all(r['league-deep'][0]['seed']==start+i for i,r in enumerate(rows))
    t=time.monotonic()
    with ProcessPoolExecutor(2,initializer=init) as pool,path.open('a') as f:
        for block in pool.map(batch,range(start+len(rows),start+n,4)):
            for row in block:f.write(json.dumps(row,separators=(',',':'))+'\n')
            f.flush();rows.extend(block)
            if len(rows)%32==0:print(len(rows),round(time.monotonic()-t,1),flush=True)
    assert len(rows)==n
    report=score(rows)
    write(OUT/'scores.json',report)
    print({k:(v['win']['mean'],v['net']['mean']) for k,v in report.items()})
