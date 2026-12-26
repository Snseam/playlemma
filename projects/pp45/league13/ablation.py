"""Fixed net utility, identical initial state and matched samples. Throughput sensitivity, no formal reselection."""
from gpu_train import *
import gpu_train
import copy
D=Path('league13_data')
def main():
    t=monotonic();torch.manual_seed(13341);torch.set_num_threads(1)
    paths=sorted(Path('pack').glob('*.npz'));assert len(paths)==144
    z=[dict(np.load(p,allow_pickle=False)) for p in paths]
    b=[parts(z,p) for p in (0,1)]
    x=torch.cat([a['x'] for a in b]);mask=torch.cat([a['ids']==0 for a in b])
    split=tensor(np.concatenate([np.repeat(np.arange(len(z)),[len(g['a'+str(p)]) for g in z]) for p in (0,1)]))
    pay=tensor(np.concatenate([g['pay'][0]/g['mass'] for g in z])).float()
    res=dict(gpu=torch.cuda.get_device_name(),source=sha(Path(__file__)),base=sha(Path('gpu_train.py')),runs={})
    net=nn.Sequential(nn.Linear(128,192),nn.ReLU(),nn.Linear(192,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).cuda()
    init=copy.deepcopy(net.state_dict())
    def epoch(opt,scale,perm,bs,y,w):
        for idx in perm.split(bs):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                v=net(x[idx]).squeeze(-1).float().masked_fill(mask[idx],-1e8)
                loss=((-(v.log_softmax(1)*y[idx]).sum(1))*w[idx]).mean()
            scale.scale(loss).backward();scale.step(opt);scale.update()
    # Hold event order constant. Same rows and epochs, different update count.
    for k,mix in enumerate([0.,.06,.20]):
        y,w,curve=cfr(b,pay,mix,256)
        idx=torch.where(split<120)[0];valid=torch.where(split>=120)[0]
        torch.manual_seed(13077)
        perms=[idx[torch.randperm(len(idx),device='cuda')] for _ in range(24)]
        for bs in [4096,16384,32768]:
            net.load_state_dict(init)
            opt=torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
            scale=torch.amp.GradScaler('cuda')
            epoch(opt,scale,perms[0],bs,y,w)
            net.load_state_dict(init)
            opt=torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
            scale=torch.amp.GradScaler('cuda')
            torch.cuda.synchronize();start=monotonic()
            for order in perms:epoch(opt,scale,order,bs,y,w)
            torch.cuda.synchronize();dt=monotonic()-start
            with torch.no_grad():
                pred=net(x[valid]).squeeze(-1).masked_fill(mask[valid],-1e8)
                ce=float((-(pred.log_softmax(1)*y[valid]).sum(1)*w[valid]).sum()/w[valid].sum())
            tag='m%d_b%d'%(k,bs)
            r=dict(seconds=dt,mix=mix,batch=bs,effective_samples=len(idx)*len(perms),samples_per_s=len(idx)*len(perms)/dt,ce=ce,curve=curve)
            res['runs'][tag]=r;print(tag,dt,ce,flush=True)
            if bs==4096:
                f=D/(tag+'.npz')
                np.savez(f,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
                r['sha']=sha(f)
    res.update(seconds=monotonic()-t,peak=torch.cuda.max_memory_allocated())
    (D/'extra.json').write_text(json.dumps(res,indent=2));print('FINISHED',flush=True)
if __name__=='__main__':
    m=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','300'],stdout=(D/'extra.csv').open('w'))
    try:main()
    finally:m.terminate();m.wait()
