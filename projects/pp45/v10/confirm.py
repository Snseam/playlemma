"""A single frozen candidate, paired hands and two non-overlapping confirmation batches."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json
from .policy import ROOT,config
from .arena import _sources,run
from .measure import measure,corpus
from pp45.arena import save

OUT=ROOT/'v10_data'/'confirmation'
def plan():
    f=ROOT/'v10_data/devspec2.json'
    models=json.loads(f.read_text())
    names=['M-wide','L-deep','T-wide','M-deep','L-wide']
    timing={k:models[k] for k in names}
    timing.update({k:config(k) for k in ('V9','K8','K8fast')})
    return dict(model='L-deep',campaign='round2 locked once before evaluation, no later model eligible',
        choice='top observed time-mode win rates against both opponents among round1 and round2 on 623000001..623000768',
        timing=timing,batches={'A':641001001,'B':642001001},deals_each=14000,opponents=['K8','V9'],
        criteria='per opponent both batches need deal-level win CI lower > .50 and net CI lower > 0',
        time_rule='nonforced mean thread CPU and wall <= simultaneous reference means. K8 also timed at faster FMA. No per-move timeout.',
        holdout_seed=618000001,per_stratum=250,source_sha256=_sources(),program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--freeze-only',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    p=plan();fp=OUT/'protocol.json'
    if not fp.exists():save(fp,p)
    if json.loads(fp.read_text())!=p:raise RuntimeError('protocol changed')
    print('protocol',hashlib.sha256(fp.read_bytes()).hexdigest(),flush=True)
    if args.freeze_only:return
    td=OUT/'timing'
    td.mkdir(exist_ok=True)
    if not (td/'warmup.json').exists():save(td/'warmup.json',corpus(p['holdout_seed']+1000000,10,10))
    result=td/'timing.json'
    timing=json.loads(result.read_text()) if result.exists() else measure(p['timing'],p['holdout_seed'],p['per_stratum'],td)
    assert timing['policies']==p['timing']
    check={}
    for n,s in timing['summary'].items():
        means=[s['nonforced'][k+'_ms']['mean_ms'] for k in ('thread_cpu','wall')]
        print(n,means,flush=True)
        check[n]=means
    keep=p['model']
    match=sum(row['results']['K8']['action']!=row['results']['K8fast']['action'] for row in timing['rows'])
    flags={op:all(x<=y for x,y in zip(check[keep],check[op])) for op in ('K8','K8fast','V9')}
    save(OUT/'budget.json',dict(means=check,eligible=flags,alternative_k8_disagreements=match))
    for op in p['opponents']:
        for label,start in p['batches'].items():
            folder=OUT/(op+'-'+label)
            if (folder/'summary.json').exists():continue
            result=run(folder,p['timing'][keep],p['timing'][op],start,p['deals_each'],args.workers)
            print('completed',op,label,result['win_rate'],result['net'],flush=True)
if __name__=='__main__':main()
