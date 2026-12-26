"""GPU-resident listwise policy improvement on public-view, shared-world labels."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from math import sqrt
import json
import numpy as np
from challenge.refine import restore, offsets
from compact.small import restore as small_restore
from .distill import BASE, atomic_json, model_from_parameters, export

LR = (.00019, .00014, .00010, .00008, .00006, .000045, .00003, .000015)
WEIGHTS = {'large': BASE/'challenge_data/v6-4.bin', 'small': BASE/'compact_data/light-8.bin'}
DEFAULT_SHA = {'large':'1e99cf0c42863e2fb495b272dec08e604a0d57938bed6522a5e96ae726a9cb93',
               'small':'89772be289c5eed274ce0ecec9c101302eb1544a3194dce223bb54ef4e5e4a98'}


def digest(file):
    h=sha256()
    with file.open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()


def pack(rows, device):
    """Rows for one decision stay together. Validate before padding."""
    import torch
    starts=offsets(rows)
    sizes=rows[starts,0].astype('i')
    if not len(sizes) or sizes.max()>32 or not np.isfinite(rows).all():
        raise ValueError('invalid label set')
    mask=np.arange(sizes.max()) < sizes[:,None]
    if not np.array_equal(rows[:,6],np.nonzero(mask)[1]):
        raise ValueError('broken candidate order')
    def padded(a):
        x=np.zeros((*mask.shape,*a.shape[1:]),dtype='f')
        x[mask]=a
        return torch.from_numpy(x).to(device)
    x=padded(rows[:,7:])
    valid=torch.from_numpy(mask).to(device)
    meta=padded(rows[:,1:6])
    n=torch.as_tensor(sizes[:,None],device=device,dtype=torch.float32)
    q=meta[:,:,0]
    score=(meta[:,:,1]+3*meta[:,:,2])/21.
    top=score.masked_fill(~valid,-1e4).amax(1)
    scale=(1+((top-score[:,0])*4).clamp(max=1)+.32*(meta[:,0,3]>=9)+
           .38*x[:,0,381]*meta[:,0,4]+.30*x[:,0,161:164].sum(1))
    constant=(-(score-score.sum(1,keepdim=True)/n)-.09*q)/n-.045*distribution(score,valid)
    return x,valid,n,constant,scale[:,None],meta


def distribution(value, valid):
    return (value/.075).masked_fill(~valid,-1e4).softmax(1)


def signal(p, valid, n, constant, scale):
    """Same injected output derivative as compact.train, including its anchor."""
    p=p.detach().float()
    avg=(p*valid).sum(1,keepdim=True)/n
    return (((1.09*p-avg)/n+constant+.045*distribution(p,valid))*valid*scale)/len(p)


def validate(model, data):
    import torch
    x,mask,n,_,_,meta=data
    with torch.no_grad():
        p=torch.cat([model(part).squeeze(-1) for part in x.split(2048)])
        selected=p.masked_fill(~mask,-1e4).argmax(1,keepdim=True)
        value,sign=meta[:,:,1],meta[:,:,2]
        score=value+3*sign
        regret=score.masked_fill(~mask,-1e4).amax(1,keepdim=True)-score.gather(1,selected)
        d=(p-score/21)*mask
        mse=((d-d.sum(1,keepdim=True)/n).square()*mask).sum(1)/n[:,0]
        return dict(n=len(p),regret=regret.mean().item(),match=(regret==0).float().mean().item(),
                    value=value.gather(1,selected).mean().item(),
                    win_rate=((1+sign.gather(1,selected))*.5).mean().item(),centered_mse=mse.mean().item())


def fit(a):
    import torch
    t0=perf_counter()
    device=torch.device(a.device)
    cuda=device.type=='cuda'
    torch.set_num_threads(a.cpu_threads)
    if not cuda and a.precision=='amp':raise ValueError('AMP needs CUDA')
    if cuda:torch.cuda.reset_peak_memory_stats()
    meta=json.loads(a.meta.read_text())
    if digest(a.data)!=meta['sha256']:raise ValueError('label checksum')
    base=a.base or WEIGHTS[a.shape]
    bh=digest(base)
    if (not a.base and bh!=DEFAULT_SHA[a.shape]) or (a.base_sha and bh!=a.base_sha):
        raise ValueError('weight checksum')
    params=(restore if a.shape=='large' else small_restore)(base)
    model=model_from_parameters(params,device)
    rows=np.memmap(a.data,dtype='<f4',mode='r').reshape(-1,391)
    if len(rows)!=meta['rows'] or not 0<meta['split_row']<len(rows):raise ValueError('invalid data split')
    cut=meta['split_row']
    train=pack(rows[:cut],device)
    test=pack(rows[cut:],device)
    g=len(train[0])
    rng=np.random.default_rng(a.seed)
    opt=torch.optim.Adam(model.parameters(),lr=LR[0],fused=cuda,foreach=not cuda)
    amp=a.precision=='amp'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    def sync():
        if cuda:torch.cuda.synchronize()
    report=dict(shape=a.shape,device=a.device,torch=torch.__version__,cpu_threads=a.cpu_threads,
                precision=a.precision,seed=a.seed,baseline=base.name,baseline_sha256=bh,
                data_sha256=meta['sha256'],groups=g,rows=cut,validation_rows=len(rows)-cut,
                initial=validate(model,test),batch_groups=a.batch_groups,lr_scale=a.lr_scale,
                selection='minimum validation regret on held out deals',curve=[])
    if cuda:report.update(gpu=torch.cuda.get_device_name())
    a.out.mkdir(parents=True,exist_ok=False)
    step=0
    sync()
    ti=perf_counter()
    report['load_seconds']=ti-t0
    for epoch in range(a.epochs):
        lr=LR[epoch]*a.lr_scale
        t=perf_counter()
        for begin in rng.permutation(np.arange(0,g,a.batch_groups)):
            sl=slice(int(begin),int(begin)+a.batch_groups)
            x,valid,n,c,s=[arr[sl] for arr in train[:5]]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                p=model(x).squeeze(-1)
            grad=signal(p,valid,n,c,s)
            scaler.scale(p).backward(grad)
            step+=1
            opt.param_groups[0].update(lr=lr,eps=1e-8/sqrt(1-.999**step))
            scaler.step(opt)
            scaler.update()
        sync()
        seconds=perf_counter()-t
        val=validate(model,test)
        if not np.isfinite(list(val.values())).all():raise ValueError('non-finite validation')
        path=a.out/f'{a.shape}-{epoch+1}.bin'
        row=dict(epoch=epoch+1,lr=lr,train_seconds=seconds,rows_per_second=cut/seconds,
                 file=path.name,sha256=export(model,path),scaler_scale=scaler.get_scale(),**val)
        report['curve'].append(row)
        report['selected']=min(report['curve'],key=lambda r:r['regret'])
        report['total_seconds']=perf_counter()-ti
        report['end_to_end_seconds']=perf_counter()-t0
        if cuda:report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        atomic_json(a.out/'report.json',report)
        print(a.out,epoch+1,round(val['regret'],6),round(seconds,4),flush=True)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--cpu-threads',type=int,default=2)
    ap.add_argument('--precision',choices=['fp32','amp'],default='fp32')
    ap.add_argument('--shape',choices=['large','small'],default='large')
    ap.add_argument('--base',type=Path)
    ap.add_argument('--base-sha')
    ap.add_argument('--data',type=Path,default=BASE/'compact/cache/search.bin')
    ap.add_argument('--meta',type=Path,default=BASE/'compact_data/generate.json')
    ap.add_argument('--seed',type=int,default=974215)
    ap.add_argument('--batch-groups',type=int,default=192)
    ap.add_argument('--epochs',type=int,choices=range(1,9),default=8)
    ap.add_argument('--lr-scale',type=float,default=1.)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if min(args.lr_scale,args.batch_groups,args.cpu_threads)<=0:ap.error('positive options required')
    fit(args)

if __name__=='__main__':main()
