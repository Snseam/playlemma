"""Compress past search behavior from development games into the league policy."""
from .train import *
import gzip,sys
def features(batch):
    out=[[],[]]
    for seed,*games in batch:
        seen=set()
        for seat,(steps,winner,score) in enumerate(games):
            s=deal(seed)
            for i in steps:
                v=View.from_state(s)
                if len(v.actions)>1 and v.history not in seen:
                    seen.add(v.history)
                    q,_,buf=net('v12_data/fit1/e6.bin').infer(v,(),0,True)
                    j=next((j for j,a in enumerate(v.actions) if v.hand==a.cards),i)
                    ids=sorted(range(len(q)),key=lambda k:-q[k])[:8]
                    if j not in ids:ids[-1]=j
                    x=np.zeros((8,387),'f')
                    x[:len(ids),0]=1;x[ids.index(j),1]=1;x[:len(ids),2]=np.asarray(q)[ids]
                    x[:len(ids),3:]=np.frombuffer(bytes(buf),'f').reshape(-1,384)[ids]
                    out[int(seed%10==0)].append(x)
                s=s.play(v.actions[i])
            if (s.winner,s.scores[seat])!=(winner,score):raise ValueError(seed)
    return [np.array(x) for x in out]
def main(tag,initialize,epochs):
    import torch
    torch.manual_seed(79054);torch.set_num_threads(1)
    start=time.monotonic();out=Path('v12_data')/tag;out.mkdir()
    path=Path('olddev.gz')
    if digest(path)!=sys.argv[1]:raise ValueError('input')
    games=[json.loads(line) for line in gzip.open(path)]
    assert len({x[0] for x in games})==len(games)==33740
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        items=[]
        for k,pair in enumerate(pool.map(features,[games[i:i+256] for i in range(0,len(games),256)])):
            items.append([torch.from_numpy(x).to('cuda') for x in pair if x.size])
            if k%16==0:print('loaded',k,round(time.monotonic()-start,2),flush=True)
    tr,va=[torch.cat(g) for g in zip(*items,strict=True)];del items
    base=Path('compact_data/small-5.bin')
    model=model_from_parameters(initialize(base),'cuda')
    report=dict(games=len(games)*2,train=len(tr),valid=len(va),base=digest(base),input=digest(path),source=digest(__file__),curve=[])
    opt=torch.optim.AdamW(model.parameters(),lr=.00016,fused=True)
    scaler=torch.amp.GradScaler('cuda')
    def compute(a):
        with torch.autocast('cuda',dtype=torch.float16):q=model(a[:,:,3:]).squeeze(-1).float()
        mask=a[:,:,0].bool()
        lp=torch.log_softmax((q/.054).masked_fill(~mask,-1e4),1)
        anchor=torch.softmax((a[:,:,2]/.054).masked_fill(~mask,-1e4),1)
        xent=-(lp*a[:,:,1]).sum(1)
        loss=.52*xent.mean()-.48*(anchor*lp).sum(1).mean()+1.3*((q-a[:,:,2]).square()*mask).mean()
        return loss,torch.stack([xent.sum(),(lp.argmax(1)==a[:,:,1].argmax(1)).sum()]).detach()
    for epoch in range(epochs+1):
        if epoch:
            for idx in torch.randperm(len(tr),device='cuda').split(1024):
                opt.zero_grad(set_to_none=True)
                loss,_=compute(tr[idx]);scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        with torch.no_grad():ce,acc=(torch.stack([compute(b)[1] for b in va.split(2048)]).sum(0)/len(va)).tolist()
        row=dict(epoch=epoch,cross_entropy=ce,recall=acc,elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
        if epoch:row.update(sha256=export(model,out/f'e{epoch}.bin'))
        print(row,flush=True);report['curve'].append(row);save(out/'report.json',report)
    print('IMIT_OK')

