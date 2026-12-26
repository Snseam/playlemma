"""Measure the overlap of a new CPU shard and useful GPU soft labels for prior shards."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median
import json,time,sys
from .generate import generate,build,digest
from .train import init,load,shards,batch_iter,predict,CACHE,OUT,torch,atomic_json
import numpy as np

def cpu(folder):
    start=time.monotonic()
    rep=generate(folder,317010001,shards=5,deals=380,workers=5)
    return dict(seconds=time.monotonic()-start,groups=rep['groups'],actions=rep['rows'],
        sha256=sha256(''.join(digest(p) for p in sorted(folder.glob('shard-*/*.bin'))).encode()).hexdigest())

@torch.no_grad()
def score(teacher,data,save=None):
    start=time.monotonic();outputs=[]
    for x in batch_iter(data,1024,False):
        outputs.append(predict(teacher,x).half())
    packed=torch.cat([p.flatten() for p in outputs])
    if not packed.isfinite().all():raise ValueError('NaN')
    values=packed.cpu().numpy()
    if save:np.save(save,values)
    return dict(seconds=time.monotonic()-start,groups=sum(len(x[0]) for x in data),
        padded_outputs=values.size,sha256=sha256(values.tobytes()).hexdigest())

def main():
    torch.set_num_threads(1)
    out=OUT/'overlap.json'
    if out.exists():raise FileExistsError(out)
    build()
    root=CACHE/'overlap'
    root.mkdir(exist_ok=False)
    model=init('T',OUT/'round3/T-deep/weights.npz').eval()
    data,sources=load(shards(CACHE/'canonical')[:2])
    score(model,data,root/'tdeep.npy')
    cpu(root/'warm')
    report=dict(source=sources,teacher=digest(OUT/'round3/T-deep/weights.npz'),
        groups_per_run=sum(len(x[0]) for x in data),rounds=[],warmup=True,device=torch.cuda.get_device_name(),
        scope='5 concurrent native CPU workers generating 1900 new deals and teacher scoring two prior resident shards. Includes serialization of CPU labels, D2H and hashes. Excludes one-time compilation, model and data loading. Each repeat replays identical work, counted once.')
    with ThreadPoolExecutor(1) as pool:
        for i in range(3):
            trial={}
            for key in (('serial','parallel') if i%2==0 else ('parallel','serial')):
                start=time.monotonic();folder=root/(str(i)+key)
                if key=='parallel':
                    future=pool.submit(cpu,folder)
                    b=score(model,data);a=future.result()
                else:
                    a=cpu(folder);b=score(model,data)
                trial[key]=dict(cpu=a,gpu=b,seconds=time.monotonic()-start)
                print(i,key,trial[key]['seconds'],a['sha256'][:10],b['sha256'][:10],flush=True)
            report['rounds'].append(trial)
    for field in ('cpu','gpu'):
        if len({x[field]['sha256'] for r in report['rounds'] for x in r.values()})!=1:raise ValueError(field+' labels differ')
    for key in ('serial','parallel'):
        report[key+'_median_s']=median(x[key]['seconds'] for x in report['rounds'])
    report['speedup']=report['serial_median_s']/report['parallel_median_s']
    atomic_json(out,report)
    print('OVERLAP_OK',report['speedup'],flush=True)
if __name__=='__main__':main()
