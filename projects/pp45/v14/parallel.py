"""Measure whole-pipeline scaling and generate a higher-budget ranking audit."""
import json,gzip,time,multiprocessing as mp,hashlib
from concurrent.futures import ProcessPoolExecutor
from .inputs import D,BASE,sha,np,deal,View,sample_hands
from gpu.bulk import Bulk
from functools import lru_cache
@lru_cache(1)
def engine():
    return Bulk(weights=BASE/'v12_data/roller/e11.bin',root=BASE/'v12_data/imit/e7.bin',chunk_size=8192)
def process(args):
    games,worlds=args
    r=engine();rows=[]
    for g in games:
        s=deal(g['seed'])
        for a in g['steps']:
            v=View.from_state(s)
            if len(v.actions)>1 and 2<=v.opp_n<=6 and not any(m.cards==v.hand for m in v.actions):
                rows.append((g['seed'],v,a))
            s=s.play(v.actions[a])
    q=r.roots([v for _,v,_ in rows])
    jobs=[];meta=[]
    for (seed,v,a),y in zip(rows,q):
        ids=sorted(range(len(y)),key=lambda j:-y[j])[:8]
        if a not in ids:ids.append(a)
        h=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if len(h)!=worlds:continue
        jobs.append((v,ids,h))
        meta.append([seed,len(v.history),a,v.opp_n])
    out=[]
    for z,m,(_,ids,h) in zip(r.evaluate(jobs),meta,jobs):
        for i in ids:
            score,win=z[i]
            out.append([*m,i,sum(score),sum(win),sum(a<=-6 for a in score)])
    return out
def main():
    dest=D/'scale';dest.mkdir()
    data=[json.loads(s) for s in gzip.open('plus.gz')]
    report=dict(input=sha(BASE/'plus.gz'),runs=[])
    def execute(pool,games,n):
        start=time.monotonic()
        rows=[r for chunk in pool.map(process,[(games[i:i+24],n) for i in range(0,len(games),24)]) for r in chunk]
        sec=time.monotonic()-start
        a=np.array(rows,dtype='<i4')
        return a,dict(games=len(games),seconds=sec,rollouts=len(rows)*n,rate=len(rows)*n/sec,sha=hashlib.sha256(a.tobytes()).hexdigest())
    for k in [1,2,4]:
        with ProcessPoolExecutor(k,mp_context=mp.get_context('spawn')) as pool:
            execute(pool,data[:96],32)
            a,z=execute(pool,data[:384],384)
            z['workers']=k;report['runs'].append(z);print(z,flush=True)
            assert z['sha']==report['runs'][0]['sha']
            (dest/'report.json').write_text(json.dumps(report,indent=2))
    k=max(report['runs'],key=lambda a:a['rate'])['workers']
    with ProcessPoolExecutor(k,mp_context=mp.get_context('spawn')) as pool:
        a,z=execute(pool,data,1024)
        np.save(dest/'dense.npy',a)
        report.update(workers=k,dense=z,sha=sha(dest/'dense.npy'),done=True)
        (dest/'report.json').write_text(json.dumps(report,indent=2));print(z,flush=True)
if __name__=='__main__':main()
