"""Post-lock descriptive controls on common independent PP45 deals. No model selection."""
from . import arena
from .verify import DATA,ROOT,read,digest,require,summary
from challenge.stats import verify
from pp45.arena import save
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,multiprocessing
START=669500001
N=2048
TRIALS=[('RunFast','time'),('K8','pure'),('K8','strict'),('K48','time')]

def init(ours,op,mode):
    global counts
    player=arena._factory(ours)
    if op=='K48':
        from challenge.match import pick
        def second(v):return pick(v,'K48')[0]
    elif op=='RunFast':
        from runfast.agent import default
        model=default()
        def second(v):
            i,info=model.decide(v)
            counts.update({k:int(info[k]) for k in ('mapped','actions','unmapped','override','kicker_projection','fallback')})
            counts['decisions']+=1
            return i
    else:second=arena._factory(dict(model='K8',mode=mode))
    arena._PLAYERS=(player,second)
def pair(seed):
    global counts
    counts=Counter()
    return arena._pair(seed),counts

def main():
    out=DATA/'controls';out.mkdir(exist_ok=False)
    cfg=read(DATA/'selected/player.json')
    require(read(DATA/'confirmation/protocol.json')['candidate']==cfg,'Candidate')
    save(out/'plan.json',dict(start=START,n=N,trials=TRIALS,source=digest(ROOT/'v11/extra.py'),candidate=cfg,
         kuapao=digest(ROOT/'challenge/cache/model.js'),runfast=digest(ROOT/'runfast/cache/weights.bin'),
         rule='Exploratory comparisons only. Not timed, never used to select a candidate.'))
    for op,mode in TRIALS:
        folder=out/(op+'-'+mode);folder.mkdir()
        ours=dict(cfg,mode=mode)
        # Strict mode has no posterior, no exact late solver, and V9's policy priors.
        if mode=='strict':ours.update(bonus=1.,prior=6)
        pairs=[];counter=Counter()
        with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn'),initializer=init,
                                 initargs=(ours,op,mode)) as pool,(folder/'games.jsonl').open('x') as f:
            for x,stats in pool.map(pair,range(START,START+N),chunksize=12):
                f.write(json.dumps(x,separators=(',',':'))+'\n');counter.update(stats);pairs.append(x)
        result=summary(pairs)
        result.update(replay=verify(pairs),coverage=dict(counter),ours=ours,journal=digest(folder/'games.jsonl'))
        save(folder/'summary.json',result)
        print(op,mode,result['win_rate'],result['net'],dict(counter),flush=True)
if __name__=='__main__':main()
