"""Estimate relative action effects by holding the complete public continuation fixed."""
import json,sys,ctypes as C
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from .inputs import View,deal,D,sha,encode,np,sample_hands
from .player import Agent,shortlist,exact,finish
from v13.compact import Specialist
from v12.deep import choose

@lru_cache(1)
def setup():
    return Agent(),lru_cache(2048)(Specialist()),lru_cache(2048)(choose)

def full(s,p,opp):
    while s.winner is None:
        v=View.from_state(s)
        a=0 if len(v.actions)==1 else opp(v)
        s=s.play(v.actions[a])
    return s.scores[p],1 if s.winner==p else -1

def block(rows):
    agent,sp,deep=setup()
    out=[]
    for g in rows:
        s=deal(g['seed'])
        for a in g['steps']:
            v=View.from_state(s)
            if 2<=v.opp_n<=6 and len(v.actions)>1 and finish(v,True) is None:
                q=agent.root.infer(v,(),0)[0]
                ids=shortlist(v,q,6,.205,0)
                if len(ids)>1:
                    if v.opp_n<=3:h,c=exact(v)
                    else:
                        from collections import Counter
                        hist=Counter(sample_hands(v.hand,v.opp_n,v.history,v.seat,384))
                        h=tuple(hist);c=np.array(list(hist.values()),float)
                    if not h:s=s.play(v.actions[a]);continue
                    x=encode(v,h)
                    assert agent.roller.lib.fast11_init(agent.buf.ctypes.data_as(C.POINTER(C.c_float)),len(agent.buf))
                    labels=np.array(agent.roller.evaluate(v,ids,h))
                    old=agent.old.logits(x[:,:128])
                    new=agent.post.logits(x)
                    values=[]
                    for t,p,m in [(old,.88,.12),(new,.9,.04),(new,.6,.1),(new,1.25,.01)]:
                        u=np.exp(p*(t-t.max()));w=(1-m)*c*u/(c@u)+m*c/c.sum()
                        values.append(np.column_stack((labels@w,(labels[:,0]<=-6)@w)))
                    mat=np.column_stack([np.asarray(q)[ids],*values])
                    # Include challengers selected by different payoff weights and anchors.
                    picks={ids.index(a)} if a in ids else set()
                    for j in (1,4,7,10):
                        for bonus in (0,2.5):
                            picks.add(int((mat[:,j]+bonus*mat[:,j+1]+2*mat[:,0]).argmax()))
                    picks=sorted(picks)
                    if len(picks)>1:
                        # Symmetric continuation, only the first action changes. Never input private truth.
                        follow=sp if v.opp_n<=3 else deep
                        target=[full(s.play(v.actions[ids[i]]),v.seat,follow) for i in picks]
                        out.append([g['seed'],len(v.history),len(v.hand),v.opp_n,int(v.target is None),mat[picks].tolist(),target])
            s=s.play(v.actions[a])
    return out

def generate():
    games=[]
    for p in sorted((D/'fleet').glob('cn?-p*/games.jsonl')):
        games.extend(map(json.loads,p.open()))
    assert len(games)==4096
    with ProcessPoolExecutor(7) as pool,(D/'target.jsonl').open('w') as f:
        for k,rows in enumerate(pool.map(block,[games[i:i+16] for i in range(0,len(games),16)])):
            for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
            if k%8==0:print(k,flush=True);f.flush()
if __name__=='__main__':generate()
