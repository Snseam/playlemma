"""Probe a full-support action deviation for endgame payoff dominance on training games."""
from .inputs import D,View,deal,encode,np
from .player import Agent,exact,finish,C
from v13.compact import Specialist
from v12.deep import choose
from functools import lru_cache
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
@lru_cache(1)
def setup():return Agent()
def one(g):
    out=[];s=deal(g['seed']);agent=setup()
    for a in g['steps']:
        v=View.from_state(s)
        if len(v.actions)>1 and v.opp_n in (2,3) and finish(v,True) is None:
            hands,c=exact(v)
            assert agent.roller.lib.fast11_init(agent.buf.ctypes.data_as(C.POINTER(C.c_float)),len(agent.buf))
            rr=np.asarray(agent.roller.evaluate(v,range(len(v.actions)),hands))
            dif=rr-rr[a]
            j=np.where(np.all(dif>=0,axis=(1,2)) & np.any(dif>0,axis=(1,2)))[0]
            if len(j):
                score=(dif[j,0]+2*dif[j,1])@c/c.sum()
                i=int(j[score.argmax()])
                idx=hands.index(s.hands[1-v.seat])
                out.append([g['seed'],len(v.history),len(v.hand),v.opp_n,a,i,float(score.max()),*dif[i,:,idx].tolist()])
        s=s.play(v.actions[a])
    return out
if __name__=='__main__':
    games=[json.loads(line) for p in sorted((D/'fleet').glob('cn?-p*/games.jsonl')) for line in p.open()]
    with ProcessPoolExecutor(6) as pool:out=[z for block in pool.map(one,games,chunksize=8) for z in block]
    (D/'dominance.json').write_text(json.dumps(out));print(len(out),np.array(out).sum(0))
