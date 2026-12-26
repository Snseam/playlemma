from .player import Response
from .evidence import *
from pp45.engine import deal
from pp45.player import View
from v12 import deep,player,search
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys,time
def opponent(mode):
    if mode=='deep':return deep.choose
    if mode=='v11':return search.make(dict(mode='time',model='V11'))
    return lambda v:player.choose(v,mode)
def init(config):
    global actor,others
    from .compact import Hybrid,Specialist
    config=config.copy()
    actor=(Specialist if config.pop('specialist',False) else Hybrid if config.pop('hybrid',False) else Response)(**config);others={}
def play(args):
    mode,start,n=args
    if mode not in others:others[mode]=opponent(mode)
    other=others[mode];out=[]
    for seed in range(start,start+n):
        games=[];cost=[0,0];calls=[0,0];wall=[0,0];before=actor.counts.copy()
        shared={}
        for seat in (0,1):
            s=deal(seed);first=s.turn;steps=[]
            while s.winner is None:
                v=View.from_state(s);k=int(s.turn!=seat)
                if len(v.actions)==1:i=0
                else:
                    a=time.thread_time_ns();b=time.monotonic_ns()
                    if mode=='deep' and v.opp_n>actor.limit and not getattr(actor,'early',0.):
                        if v not in shared:shared[v]=deep.choose(v)
                        else:actor.counts['prefix_reused']+=1
                        i=shared[v]
                    else:i=(other if k else actor)(v)
                    cost[k]+=time.thread_time_ns()-a;wall[k]+=time.monotonic_ns()-b;calls[k]+=1
                if type(i)!=int or not 0<=i<len(v.actions):raise ValueError(i)
                steps.append(i);s=s.play(v.actions[i])
            games.append(dict(seed=seed,seat=seat,first=first,winner=s.winner,score=s.scores[seat],steps=steps,bombs=s.bombs,left=list(map(len,s.hands))))
        out.append(dict(games=games,cpu=cost,calls=calls,wall=wall,counts=actor.counts-before))
    return out
def run(folder,config,tasks):
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8,initializer=init,initargs=(config,)) as pool:
        for name,mode,start,n in tasks:
            file=folder/(name+'.jsonl')
            existing=file.read_text().splitlines() if file.exists() else []
            for j,r in enumerate(existing):
                if json.loads(r)['games'][0]['seed']!=start+j:raise ValueError('seed')
            with file.open('a') as f:
                args=[(mode,start+i,min(4,n-i)) for i in range(len(existing),n,4)]
                for block in pool.map(play,args):
                    for row in block:f.write(json.dumps(row,separators=(',',':'))+'\n')
                    f.flush()
            rows=[json.loads(r) for r in file.open()]
            if len(rows)!=n:raise ValueError('size')
            print(name,np.mean([[g['winner']==g['seat'],g['score']] for r in rows for g in r['games']],0),
                  np.sum([r['cpu'] for r in rows],0)/np.sum([r['calls'] for r in rows],0)/1e6,
                  sum((Counter(r['counts']) for r in rows),Counter()),flush=True)
if __name__=='__main__':
    run(D/'dev',{},[('pilot','deep',741000001,512)])
