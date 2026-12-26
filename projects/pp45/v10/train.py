"""Resident, length-bucketed public policy and search distillation."""
import argparse,time,random,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .models import make,parameter_count
from .batches import load,shards,batch_iter
from gpu.distill import atomic_json
CACHE=Path('v10/cache')
OUT=Path('v10_data')

def target(z):
    q=.54*z[:,:,0]+.46*z[:,:,1]
    return q if z.size(2)==2 else .24*q+.76*(z[:,:,2]+3*z[:,:,3])/21

def loss(out,mask,z):
    p,win,value=out.float().unbind(2)
    t=target(z)
    if z.size(2)==7:t=t*.70+z[:,:,4]*.30
    n=mask.sum(1)
    def avg(x):return (x*mask).sum(1)/n
    delta=p-t
    err=avg(delta.square())-.9*avg(delta).square()
    prob=(t/.091).masked_fill(~mask,-1e4).softmax(1)
    log=(p/.091).masked_fill(~mask,-1e4).log_softmax(1)
    result=-(prob*log).sum(1)*.26+err*8.
    if z.size(2)>=4:
        result=result+.65*avg(F.binary_cross_entropy_with_logits(win,(1+z[:,:,3])*.5,reduction='none'))+1.8*avg((value-z[:,:,2]/21).square())
        if z.size(2)==7:
            result=result+.08*avg((win.sigmoid()-z[:,:,5].sigmoid()).square())+.5*avg((value-z[:,:,6]).square())
    else:
        # During pretraining only these two heads use value proxies.
        result=result+.08*avg((win.sigmoid()-(3*t).sigmoid()).square())+.12*avg((value-t).square())
    return result.mean()

def predict(model,arr,amp=True):
    with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
        out=model(*arr[:5])
    return out.float()

@torch.no_grad()
def metrics(model,buckets,batch):
    model.eval()
    rows=[]
    for arr in batch_iter(buckets,batch,False):
        mask,z=arr[-2:]
        p=predict(model,arr)[:,:,0].masked_fill(~mask,-1e4)
        y=target(z).masked_fill(~mask,-1e4)
        err=y.amax(1)-y.gather(1,p.argmax(1,keepdim=True))[:,0]
        top=y.gather(1,p.topk(3,dim=1).indices).amax(1)
        rows.append(torch.stack([err,(err<1e-6).float(),(top>=y.amax(1)-1e-6).float()],1))
    values=torch.cat(rows)
    reg,match,recall=values.mean(0).tolist()
    if not np.isfinite(reg):raise ArithmeticError('non-finite validation')
    return dict(groups=len(values),regret=reg,match=match,top3=recall)

def export(model,out,valid):
    temp=out/'new.npz'
    np.savez(temp,**{k:v.detach().float().cpu().numpy() for k,v in model.state_dict().items()})
    temp.replace(out/'weights.npz')
    model.eval()
    with torch.no_grad():
        row=max(valid,key=lambda a:len(a[0]) if a[1].size(1)>1 else 0)
        arr=[x[:1] for x in row]
        n=int(arr[2][0]);a=int(arr[5][0].sum())
        v=predict(model,arr,False)[0,:a].cpu().numpy()
        np.savez(out/'fixture.npz',ranks=arr[0][0].cpu().numpy(),history=arr[1][0,:n].cpu().numpy(),
                 global_x=arr[3][0].cpu().numpy(),actions=arr[4][0,:a].cpu().numpy(),output=v)
    return hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest()

def init(name,path=None):
    model=make(name).cuda()
    if path:
        with np.load(path,allow_pickle=False) as z:model.load_state_dict({k:torch.tensor(z[k],device='cuda') for k in z.files})
    return model

def stage(model,name,training,valid,options,label,epochs,batch,lr,teacher=None):
    path=options.out/(name+'-'+label)
    checkpoint=CACHE/options.out.name/(name+'-'+label+'-state.pt')
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    path.mkdir(exist_ok=options.resume,parents=True)
    if teacher is not None:
        teacher.eval()
        with torch.no_grad():
            for arr in training:
                if arr[-1].size(2)==7:arr[-1]=arr[-1][:,:,:4]
                q=torch.cat([predict(teacher,[x[i:i+512] for x in arr]) for i in range(0,len(arr[0]),512)])
                arr[-1]=torch.cat([arr[-1],q],dim=-1)
    torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=2e-5,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=2000)
    count=sum(len(x[0]) for x in training)
    report=dict(name=name,parameters=parameter_count(model),stage=label,groups=count,batch=batch,
                seed=options.seed,precision='AMP fp16 + FP32 loss and optimizer',gpu=torch.cuda.get_device_name(),
                epochs=epochs,lr=lr,teacher=teacher is not None,curve=[])
    start_epoch=0
    if options.resume and checkpoint.is_file():
        prev=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if any(report[k]!=prev['report'][k] for k in ('name','stage','epochs','groups','batch','seed','lr')):raise ValueError('resume configuration differs')
        model.load_state_dict(prev['model']);opt.load_state_dict(prev['opt']);scaler.load_state_dict(prev['scaler'])
        torch.cuda.set_rng_state(prev['cuda_rng']);random.setstate(prev['random_rng'])
        report=prev['report'];start_epoch=len(report['curve'])
    for ep in range(start_epoch,epochs):
        start=time.monotonic();model.train()
        rate=lr*(.12+.88*(.5+.5*np.cos(np.pi*ep/epochs)))
        opt.param_groups[0]['lr']=float(rate)
        running=torch.zeros((),device='cuda')
        for arr in batch_iter(training,batch):
            opt.zero_grad(set_to_none=True)
            outputs=predict(model,arr)
            val=loss(outputs,arr[-2],arr[-1])
            weighted=val*min(1.,len(arr[0])/max(batch*.35,1))
            scaler.scale(weighted).backward()
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,foreach=True)
            scaler.step(opt);scaler.update()
            running+=val.detach()*len(arr[0])
        torch.cuda.synchronize()
        seconds=time.monotonic()-start
        test=metrics(model,valid,batch)
        row=dict(epoch=ep+1,train_seconds=seconds,groups_per_second=count/seconds,loss=running.item()/count,
                 lr=float(rate),scale=scaler.get_scale(),**test)
        report['curve'].append(row)
        if test['regret']<report.get('selected',{}).get('regret',1e6):
            report['selected']=dict(row,sha256=export(model,path,valid))
        report['peak_allocated']=torch.cuda.max_memory_allocated()
        report['peak_reserved']=torch.cuda.max_memory_reserved()
        report['training_seconds']=sum(r['train_seconds'] for r in report['curve'])
        atomic_json(path/'report.json',report)
        tmp=checkpoint.with_suffix('.part')
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
                        report=report,cuda_rng=torch.cuda.get_rng_state(),random_rng=random.getstate()),tmp)
        tmp.replace(checkpoint)
        print(name,label,ep+1,'s',round(seconds,2),'g/s',round(count/seconds),'loss',round(row['loss'],5),
              'regret',round(row['regret'],5),'top3',round(row['top3'],4),'MB',report['peak_allocated']//10**6,flush=True)
    return init(name,path/'weights.npz')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=OUT/'round1')
    ap.add_argument('--models',default='MLT')
    ap.add_argument('--seed',type=int,default=1171001)
    ap.add_argument('--batch',type=int,default=1536)
    ap.add_argument('--epochs',type=int,default=9)
    ap.add_argument('--teacher-epochs',type=int,default=6)
    ap.add_argument('--refine',type=int,default=6)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--shards',type=int,default=6)
    ap.add_argument('--only-base',action='store_true')
    ap.add_argument('--only-search',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    print('start',args,torch.cuda.get_device_name(),torch.__version__,flush=True)
    if not args.only_search:
        paths=shards(CACHE/'canonical')[:args.shards]
        if len(paths)!=args.shards:raise ValueError('incomplete teacher shards')
        train,source=load(paths)
        valid,vsource=load(shards(CACHE/'valid'))
        atomic_json(args.out/'data.json',dict(train=source,validation=vsource))
        torch.cuda.empty_cache()
        for name in args.models:
            model=init(name)
            stage(model,name,train,valid,args,'base',args.teacher_epochs if name=='T' else args.epochs,
                  min(args.batch,768) if name=='T' else args.batch,.00043 if name=='T' else .0015)
            del model
        del train,valid
        torch.cuda.empty_cache()
    if args.only_base:return
    paths=[CACHE/n/'train' for n in ('search','search2')]
    train,source=load(paths)
    valid,vsource=load([p.parent/'validation' for p in paths])
    atomic_json(args.out/'search.json',dict(train=source,validation=vsource))
    for name in args.models:
        model=init(name,args.out/(name+'-base')/'weights.npz')
        stage(model,name,train,valid,args,'search',args.refine,512,.000075 if name=='T' else .00022)
    if 'T' in args.models:
        teacher=init('T',args.out/'T-search/weights.npz')
        for name in args.models:
            if name=='T':continue
            model=init(name,args.out/(name+'-base')/'weights.npz')
            stage(model,name,train,valid,args,'kd',args.refine,512,.00022,teacher)
    print('ALL_TRAIN_OK',flush=True)

if __name__=='__main__':main()
