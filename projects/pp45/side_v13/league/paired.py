"""Recompute changed paths after new training. No cached opponent action after first divergence."""
from .matches import Extra,init,choose,League,Specialist,View,deal,OUT,read,write,digest,score,np,json
from .history import interested
from concurrent.futures import ProcessPoolExecutor
def start():
    global tuned,base,opponents
    tuned=Extra();tuned.coef=np.array(read(OUT/'robust.json')['weights'])
    base=League('safe')
    opponents={'deep':choose,'specialist':Specialist()}
def replay(record):
    out={};tested=0
    for op in opponents:
        out['league-'+op]=record['league-'+op]
        revised=[]
        for g in record['league-'+op]:
            seed,seat=g['seed'],g['seat'];s=deal(seed);steps=[];same=True
            while s.winner is None:
                v=View.from_state(s)
                if len(v.actions)==1:i=0
                elif v.seat==seat and interested(v):
                    i=tuned(v);tested+=1
                elif same:i=g['steps'][len(steps)]
                elif v.seat==seat:i=base(v)
                else:i=opponents[op](v)
                if same and g['steps'][len(steps)]!=i:same=False
                steps.append(i);s=s.play(v.actions[i])
            revised.append(dict(g,steps=steps,winner=s.winner,score=s.scores[seat],left=list(map(len,s.hands)),bombs=list(s.bombs)))
        out['extra-'+op]=revised
    return out,tested
if __name__=='__main__':
    p=[OUT/'games.jsonl']+sorted((OUT/'cn2/results/out').glob('*.jsonl'))
    previous=[json.loads(r) for path in p for r in path.open()]
    assert len(previous)==1792
    with ProcessPoolExecutor(2,initializer=start) as pool:
        rows,counts=zip(*pool.map(replay,previous,chunksize=8))
    with (OUT/'tuned-games.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    result=score(rows)
    write(OUT/'tuned-scores.json',dict(reused_development_only=True,changed_policy_decisions=sum(counts),
        weights_sha=digest(OUT/'robust.json'),data_sha=digest(OUT/'tuned-games.jsonl'),scores=result))
    for k,v in result.items():print(k,v['win']['mean'],v['net']['mean'],v['net']['ci95'])
