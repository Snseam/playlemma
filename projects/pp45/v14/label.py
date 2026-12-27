"""Generate common-world continuation labels from frozen league games on T4."""
import gzip,json,time,sys
import numpy as np
from .inputs import BASE,D,sha,View,deal,sample_hands
from gpu.bulk import Bulk,build

def main(name,worlds):
    t=time.monotonic()
    if not (BASE/'gpu/cache/bulk.so').exists():build()
    roller=Bulk(weights=BASE/'v12_data/roller/e11.bin',root=BASE/'v12_data/imit/e7.bin',chunk_size=8192)
    path=BASE/(name+'.gz')
    games=[json.loads(r) for r in gzip.open(path)]
    out=D/name;out.mkdir()
    print('input',name,len(games),flush=True)
    report=dict(input=sha(path),games=len(games),worlds=worlds,parts=[],rollouts=0)
    for j in range(0,len(games),64):
        rows=[]
        for g in games[j:j+64]:
            s=deal(g['seed'])
            for a in g['steps']:
                v=View.from_state(s)
                if len(v.actions)>1 and 2<=v.opp_n<=12 and not any(m.cards==v.hand for m in v.actions):
                    rows.append((g['seed'],v,s.hands[1-v.seat],a))
                s=s.play(v.actions[a])
            assert s.scores[g['seat']]==g['score']
        q=roller.roots([v for _,v,_,_ in rows]);jobs=[];meta=[]
        for (seed,v,h,a),y in zip(rows,q,strict=True):
            ids=sorted(range(len(y)),key=lambda i:-y[i])[:6]
            if a not in ids:ids.append(a)
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
            if len(hh)<worlds:continue
            # Actual hand goes in the final column exclusively for offline verification.
            jobs.append((v,ids,hh+(h,)))
            meta.append([seed,len(v.history),v.opp_n,len(v.hand),len(ids),a,10*(v.bombs[0]-v.bombs[1]),*ids])
        raw=roller.evaluate(jobs)
        z=np.zeros((len(raw),7,worlds+1,2),'i1')
        m=np.full((len(raw),14),-1,'i4')
        for k,(d,(_,ids,hh),r) in enumerate(zip(raw,jobs,meta,strict=True)):
            z[k,:len(ids)]=np.array([d[a] for a in ids]).transpose(0,2,1)
            m[k,:len(r)]=r
            report['rollouts']+=len(hh)*len(ids)
        p=out/f'p{j:04}.npz'
        np.savez_compressed(p,z=z,m=m)
        report['parts'].append((p.name,len(z),sha(p)))
        report['seconds']=time.monotonic()-t
        (out/'run.json').write_text(json.dumps(report,indent=2))
        print(j,len(z),report['rollouts'],round(report['seconds'],2),flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
