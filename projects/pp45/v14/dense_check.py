import json,gzip,hashlib
from .inputs import D,sha,np
from .usage import load,stats

def audit():
    path=D/'scale'
    report=json.loads((path/'report.json').read_text())
    assert sha(path/'dense.npy')==report['sha'] and sha(D/'cache/plus.gz')==report['input']
    dense=np.load(path/'dense.npy')
    assert hashlib.sha256(dense.tobytes()).hexdigest()==report['dense']['sha']
    assert len(set(r['sha'] for r in report['runs']))==1
    lookup={(s,t,i):[net/1024,sign/1024] for s,t,a,n,i,net,sign,risk in dense}
    changes={};counts={}
    for f in sorted((D/'plus').glob('*.npz')):
        with np.load(f) as data:m,z=data['m'],data['z']
        for row,labels in zip(m,z):
            seed,t,n,own,k,a,bomb=row[:7];ids=row[7:7+k]
            if n>6 or not all((seed,t,i) in lookup for i in ids):continue
            full=np.array([lookup[seed,t,i] for i in ids]);tag='2-3' if n<=3 else '4-6'
            top=int((full@[1.,2.]).argmax())
            for j in (96,192,384):
                y=labels[:k,:j].mean(1)
                choice=int((y@[1.,2.]).argmax())
                key=f'{tag}/{j}'
                counts[key]=counts.get(key,0)+1
                changes[key]=changes.get(key,0)+int(choice!=top)
    rows=load(path/'gpu.csv')
    last=max(i for i,r in enumerate(rows) if r[1]>0)
    run=stats(rows[:last+1])
    win=stats([r for r in rows[:last+1] if r[0]>rows[last][0]-report['dense']['seconds']])
    result=dict(counts=counts,changes=changes,scope='Uniform ranking, first j vs nested 1024, score + 2 * sign without prior. Descriptive only.',to_last_active=run,last_window_estimate=win)
    (D/'dense-check.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':audit()
