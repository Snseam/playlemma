"""Training-only supervised range estimation and payoff calibration on CUDA."""
from .label import *
from .evidence import model,evidence
from concurrent.futures import ProcessPoolExecutor
import time
def encode(rows):
    x=[];valid=[]
    for pair in rows:
        for g in pair:
            s=deal(g['seed'])
            for a in g['steps']:
                v=View.from_state(s)
                if v.seat!=g['seat'] and len(v.actions)>1 and 1<v.opp_n<15 and not any(m.cards==v.hand for m in v.actions):
                    h=sample_hands(v.hand,v.opp_n,v.history,v.seat,31)
                    if len(h)==31:
                        x.append(features(v,(s.hands[g['seat']],)+h));valid.append(g['seed']>=716170001)
                s=s.play(v.actions[a])
    return np.asarray(x),np.asarray(valid)
def calibrate(report,torch):
    parts=[]
    for item in report['batches']:
        p=OUT/item['name'];assert digest(p)==item['sha']
        with np.load(p) as data:
            z=torch.tensor(data['z'],device='cuda',dtype=torch.float32)
            meta=torch.tensor(data['q'],device='cuda',dtype=torch.float64)
            ids=torch.arange(6,device='cuda')[None,:]
            q=torch.gather(meta,1,ids+6+meta[:,5:6].long()).float()
            mask=ids<meta[:,5:6]
            mask=mask & (q>=q[:,:1]-.205)
            mean=z[:,:,:-1].mean(2)
            feats=torch.stack((mean[:,:,0],mean[:,:,1],q),2)
            target=z[:,:,-1,0];x=feats-feats[:,:1];y=target-target[:,:1]
            keep=mask & (ids>0)
            a=torch.cat((x,y[:,:,None],meta[:,2:3,None].float().expand(-1,6,1), (meta[:,0:1,None]>=716170001).float().expand(-1,6,1)),2)
            parts.append(a[keep])
    allrows=torch.cat(parts).double();out={}
    for tag,cond in [('early',allrows[:,4]>6),('late',allrows[:,4]<=6)]:
        a=allrows[cond];tr=a[a[:,5]==0];va=a[a[:,5]==1]
        x=tr[:,:3];y=tr[:,3];w=torch.linalg.solve(x.T@x+.01*torch.eye(3,device='cuda'),x.T@y)
        out[tag]=dict(n=len(tr),valid=len(va),coef=w.tolist(),mse=float(((va[:,:3]@w-va[:,3])**2).mean()),null_mse=float(va[:,3].square().mean()))
    return out
def main():
    import torch
    torch.manual_seed(130917);torch.set_num_threads(1)
    dest=D/'fast';dest.mkdir()
    start=monotonic();traces=[json.loads(r) for r in gzip.open(D/'traces.gz')]
    monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','500'],stdout=(dest/'samples.csv').open('w'))
    try:
        with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
            items=list(pool.map(encode,[traces[i:i+128] for i in range(0,len(traces),128)]))
        x=torch.as_tensor(np.concatenate([y[0] for y in items]),device='cuda')
        valid=torch.as_tensor(np.concatenate([y[1] for y in items]),device='cuda')
        del items
        old=np.load(ROOT/'v11_data/selected/filter.npz')
        mu=torch.as_tensor(old['mean'],device='cuda');std=torch.as_tensor(old['std'],device='cuda')
        x=((x-mu)/std).float()
        train=x[~valid];val=x[valid];del x
        report=dict(source=digest(ROOT/'v13/distill.py'),input=digest(D/'traces.gz'),train=len(train),valid=len(val),prepare=monotonic()-start,curve=[])
        print(report,flush=True)
        layers=[]
        for k in (0,2,4):
            w=old[f'{k}.weight'];layer=torch.nn.Linear(w.shape[1],w.shape[0],device='cuda')
            layer.load_state_dict({a:torch.as_tensor(old[f'{k}.{a}']) for a in ['weight','bias']})
            layers.append(layer)
            if k!=4:layers.append(torch.nn.ReLU())
        net=torch.nn.Sequential(*layers);opt=torch.optim.AdamW(net.parameters(),lr=.0015,fused=True)
        scaler=torch.amp.GradScaler('cuda');best=1e10
        for epoch in range(25):
            if epoch:
                for idx in torch.randperm(len(train),device='cuda').split(512):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.float16):
                        pred=net(train[idx]).squeeze(-1).float()
                        loss=-torch.log_softmax(pred,1)[:,0].mean()
                    scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            with torch.no_grad():
                v=torch.cat([net(a).squeeze(-1) for a in val.split(1024)])
                nll=float(-torch.log_softmax(v,1)[:,0].mean())
                report['curve'].append([epoch,nll,float((v.argmax(1)==0).float().mean()),monotonic()-start])
            if nll<best:
                best=nll
                np.savez(dest/'best.npz',mean=old['mean'],std=old['std'],**{k:t.detach().cpu().numpy() for k,t in net.state_dict().items()})
                report.update(epoch=epoch,best=best,sha=digest(dest/'best.npz'))
            write(dest/'report.json',report)
        report['training_seconds']=monotonic()-start-report['prepare'];report['peak']=torch.cuda.max_memory_allocated()
        print('net',best,flush=True)
    finally:monitor.terminate();monitor.wait()
    while not read(OUT/'run.json').get('done'):
        if monotonic()-start>720:raise RuntimeError('label timeout')
        time.sleep(2)
    report['payoff']=calibrate(read(OUT/'run.json'),torch)
    report.update(done=True,elapsed=monotonic()-start)
    write(dest/'report.json',report);print(report['payoff'],flush=True)
if __name__=='__main__':main()
