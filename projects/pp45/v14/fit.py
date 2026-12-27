"""Fit centered effects using grouped frozen continuations, with disjoint deal validation."""
from .inputs import np,D,sha
import json

def fit():
    data=list(map(json.loads,(D/'target.jsonl').open()))
    out={}
    for low,high in [(2,3),(4,6)]:
        groups=[(s,np.array(x),np.array(y)) for s,t,n,o,a,x,y in data if low<=o<=high]
        tr=[(x,y) for s,x,y in groups if s<822000000]
        va=[(x,y) for s,x,y in groups if s>=822000000]
        def center(rows):
            return np.vstack([(x-x.mean(0))/np.sqrt(len(x)) for x in rows])
        X=center([x for x,y in tr]);Y=center([y for x,y in tr])
        # Shared risk signal. Ridge toward the fast rollout to avoid fitting rare events.
        anchor=np.zeros((13,2));anchor[4,0]=anchor[5,1]=1
        anchor[0,0]=2
        reg=np.diag([.15]+[1.,4.,2.]*4)
        w=np.linalg.solve(X.T@X+reg,X.T@Y+reg@anchor)
        validation={}
        for name,weights in [('old',[2,1,2]+[0]*10),('new',[2,0,0,0,1,2]+[0]*7),('fit',w@[1,2])]:
            gains=np.array([y[(x@weights).argmax()]-y[0] for x,y in va])
            validation[name]=gains.sum(0).tolist()
        out[f'{low}-{high}']=dict(groups=len(groups),train=len(tr),valid=len(va),coeff=w.tolist(),valid_vs_first=validation)
    out['source']=sha(D/'target.jsonl')
    (D/'fit.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':fit()
