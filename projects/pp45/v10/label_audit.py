"""Evaluate all frozen policies against wider, disjoint common-world estimates."""
from .train import init,load,predict,batch_iter,OUT,CACHE,torch,atomic_json
from pathlib import Path
from hashlib import sha256
import json,sys,time

@torch.no_grad()
def evaluate(model,data):
    results=[]
    for arr in batch_iter(data,512,False):
        mask,z=arr[-2:]
        y=z[:,:,2]+3*z[:,:,3]
        q=(predict(model,arr)[:,:,0] if not isinstance(model,int) else z[:,:,model])
        def best(x):return x.masked_fill(~mask,-1000)
        y=best(y)
        q=best(q)
        opt=y.amax(1)
        idx=q.topk(5,dim=1).indices
        u=y.gather(1,idx)
        hist=arr[2]
        rows=[opt-u[:,0],(opt-u[:,0]<1e-5).float(),opt-u[:,:3].amax(1),
              (opt-u[:,:3].amax(1)<1e-5).float(),opt-u.amax(1),hist.float()]
        results.append(torch.stack(rows,dim=1))
    d=torch.cat(results)
    def stats(r):
        vals=r[:,:5].mean(0).tolist()
        return dict(groups=len(r),**dict(zip(['gap','hit','gap3','hit3','gap5'],vals)))
    return dict(all=stats(d),opening=stats(d[d[:,-1]==0]),later=stats(d[d[:,-1]>0]))

def main():
    name=sys.argv[1] if len(sys.argv)>1 else 'audit12'
    torch.set_num_threads(1)
    start=time.monotonic()
    data,details=load([CACHE/'audit'/s for s in ('train','validation')])
    report=dict(data=details,source=json.loads((OUT/'audit-samples.json').read_text())['sha256'],
                utility='net+3*win_sign, 256 public compatible samples, top14 V9 + 2 exploratory candidates',models={})
    for n,m in [('K-raw',0),('V9-raw',1)]:report['models'][n]=evaluate(m,data)
    for f in sorted(OUT.glob('round*/*/weights.npz')):
        checkpoint=sha256(f.read_bytes()).hexdigest()
        assert json.loads(f.with_name('report.json').read_text())['selected']['sha256']==checkpoint
        n=f.parent.name
        result=evaluate(init(n[0],f).eval(),data)
        report['models'][n]=dict(result,sha256=checkpoint)
        print(n,result['all'],flush=True)
    report['wall_seconds']=time.monotonic()-start
    atomic_json(OUT/(name+'.json'),report)

if __name__=='__main__':main()
