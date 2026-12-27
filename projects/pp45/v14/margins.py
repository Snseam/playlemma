"""Inspect realized margin, win and risk on first deviations only."""
from .inputs import D,np,View,deal,encode
from .player import Agent,exact,C
from pp45.engine import show
from pp45.player import label
from concurrent.futures import ProcessPoolExecutor
import json
from functools import lru_cache
@lru_cache(1)
def setup():return Agent()
def test(row):
    a,b=row['games']['specialist'];s=deal(row['seed'])
    for x,y in zip(a['steps'],b['steps']):
        if x!=y:break
        s=s.play(s.actions()[x])
    if s.winner is not None:return
    v=View.from_state(s)
    if v.opp_n not in (2,3):return
    x,y=(x,y) if v.seat==0 else (y,x)
    h,c=exact(v)
    agent=setup();q=agent.root.infer(v,(),0)[0]
    assert agent.roller.lib.fast11_init(agent.buf.ctypes.data_as(C.POINTER(C.c_float)),len(agent.buf))
    r=np.asarray(agent.roller.evaluate(v,[x,y],h))
    t=agent.post.logits(encode(v,h)).astype(float)
    u=c*np.exp(t-t.max());w=.98*u/u.sum()+.02*c/c.sum()
    z=r@w
    d=z[0]-z[1]
    old=int(b['winner']==1)+int(a['winner']==0)-1
    return [row['seed'],show(v.hand),v.opp_n,v.target is None,label(v.actions[x]),label(v.actions[y]),old,a['score']+b['score'],*d,q[x]-q[y],*(z[:,1]),np.min(r[0,0]),np.min(r[1,0])]
if __name__=='__main__':
    paths=sorted((D/'fleet').glob('cn?-*/games.jsonl'))
    with ProcessPoolExecutor(6) as pool:
        for p in paths:
            if 'pilot' in str(p) or 'plus' in str(p):continue
            out=[a for a in pool.map(test,map(json.loads,p.open()),chunksize=16) if a]
            (D/(p.parent.name+'-margins.json')).write_text(json.dumps(out,default=float))
            print(p.parent.name,len(out))
