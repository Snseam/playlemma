"""Fleet supervision, on-policy replay at terminal observations, and validation by whole deals."""
from .train import *
import ctypes as C,tarfile,io,sys
def unpack(name,h):
    f=Path(name+'.tar.zst')
    if digest(f)!=h:raise ValueError(name)
    z=C.CDLL('libzstd.so.1');z.ZSTD_decompress.restype=C.c_size_t
    z.ZSTD_decompress.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t]
    tmp=C.create_string_buffer(250000000)
    buf=f.read_bytes();n=z.ZSTD_decompress(tmp,len(tmp),buf,len(buf))
    if n>len(tmp):raise ValueError(n)
    with tarfile.open(fileobj=io.BytesIO(tmp[:n]),mode='r:') as tf:
        def extract(k):return tf.extractfile(name+'/'+k).read()
        meta=json.loads(extract('generate.json'));a=extract('search.bin');groups=extract('groups.jsonl')
        if sha256(a).hexdigest()!=meta['sha256'] or sha256(groups).hexdigest()!=meta['groups_sha256']:raise ValueError('hash')
    rows=np.frombuffer(a,dtype='<f4').reshape(-1,391)
    info=[json.loads(s) for s in groups.splitlines()]
    x=np.zeros((len(info),16,391),'f');i=0
    for j,r in enumerate(info):
        k=r['rows'];b=rows[i:i+k];y=x[j,:k]
        if not (715000000<r['seed']<716000000 and (i<meta['split_row'])==(r['split']=='train') and np.all(b[:,0]==k)):raise ValueError('split')
        y[:,0]=1;y[:,1:4]=b[:,1:4];y[:,7:]=b[:,7:]
        for col,key in [(4,'k48_action'),(5,'v11_action')]:
            if r[key] in r['actions']:y[r['actions'].index(r[key]),col]=1
        i+=k
    if i!=len(rows):raise ValueError('rows')
    idx=meta['training']['groups']
    return x[:idx],x[idx:],meta

def terminals(p):
    result=[[],[]]
    for line in p.read_text().splitlines():
        seed,seat,other,steps,winner,net_score=json.loads(line)
        s=deal(seed)
        for i in steps:
            v=View.from_state(s)
            if len(v.actions)>1 and any(a.cards==v.hand for a in v.actions):
                q,_,buf=net(BASE).infer(v,(),0,True)
                j=next(j for j,a in enumerate(v.actions) if v.hand==a.cards)
                ids=[j]+sorted((k for k in range(len(q)) if k!=j),key=lambda k:-q[k])[:15]
                x=np.zeros((16,391),'f');x[:len(ids),0]=1;x[:len(ids),1]=np.array(q)[ids]
                x[:len(ids),7:]=np.frombuffer(bytes(buf),'f').reshape(-1,384)[ids]
                x[0,6]=1
                result[int((seed-701000001)%10000>=3584)].append(x)
            s=s.play(v.actions[i])
        if s.winner!=winner or s.scores[seat]!=net_score:raise ValueError(seed)
    return tuple(np.array(z) for z in result)
def main():
    import torch
    from gpu.distill import export
    out=Path('v12_data')/sys.argv[1];out.mkdir(exist_ok=False)
    t=time.monotonic()
    torch.manual_seed(119034);torch.set_num_threads(1)
    data=[unpack(name,h) for name,h in zip(sys.argv[2::2],sys.argv[3::2],strict=True)]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        end=list(pool.map(terminals,sorted(D.glob('r*/records.jsonl'))))
    def build(k):
        x=np.concatenate([r[k] for r in data+end])
        return torch.from_numpy(x).to('cuda')
    tr=build(0);va=build(1)
    base=D/'r0/e5.bin'
    model=model_from_parameters(restore(base),'cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.00007,fused=True)
    report=dict(input=sys.argv[2:],base=digest(base),code=digest(__file__),train=len(tr),valid=len(va),data=[r[2] for r in data],curve=[])
    def check(epoch):
        with torch.no_grad():
            mask=va[:,:,0].bool();terminal=va[:,0,6].bool()
            pred=model(va[:,:,7:]).squeeze(-1).masked_fill(~mask,-1e4)
            value=(va[:,:,2]+3*va[:,:,3]).masked_fill(~mask,-1e4)
            action=pred.argmax(1,keepdim=True)
            regret=value.amax(1)-value.gather(1,action)[:,0]
            return dict(epoch=epoch,regret=float(regret[~terminal].mean()),missed=int((action[terminal]!=0).sum()),terminal=int(terminal.sum()),seconds=time.monotonic()-t)
    report['initial']=check(0)
    for ep in range(1,13):
        loss_sum=[]
        for idx in torch.randperm(len(tr),device='cuda').split(512):
            a=tr[idx];mask=a[:,:,0].bool();is_end=a[:,0,6].bool()
            q=model(a[:,:,7:]).squeeze(-1)
            logp=torch.log_softmax((q/.062).masked_fill(~mask,-1e4),1)
            target=(a[:,:,2]+3*a[:,:,3])/21
            soft=torch.softmax((target/.062).masked_fill(~mask,-1e4),1)
            hist=torch.softmax((a[:,:,1]/.062).masked_fill(~mask,-1e4),1)
            teacher=.42*soft+.26*hist+.20*a[:,:,4]+.12*a[:,:,5]
            loss=torch.where(is_end,-.32*logp[:,0],-(teacher*logp).sum(1)).mean()+.75*((q-a[:,:,1]).square()*mask).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();loss_sum.append(loss.detach())
        metrics=check(ep);metrics.update(sha256=export(model,out/f'e{ep}.bin'),loss=float(torch.stack(loss_sum).mean()))
        report['curve'].append(metrics);save(out/'report.json',report);print(metrics,flush=True)
    print('FIT_OK')
if __name__=='__main__':main()
